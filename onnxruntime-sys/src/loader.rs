//! Runtime resolution and loading of the ONNX Runtime shared library.
//!
//! Only one symbol is ever looked up by name: `OrtGetApiBase`. Every other entry
//! point arrives through the [`OrtApi`] vtable it returns. That is why dynamic
//! loading costs almost nothing here, and why it removes an entire class of bug:
//! with no link-time dependency, the linked version and the loaded version cannot
//! disagree. (They did before: this crate used to link ONNX Runtime 1.8.1 while
//! the process executed the system's 1.17 DLL, and nothing noticed.)
//!
//! Resolution order is explicit-beats-implicit:
//!
//! 1. `ORT_DYLIB_PATH`, if set and non-empty. **Authoritative**: if it is set
//!    and that library will not load, the load fails there. It is never a cue
//!    to go looking for some other runtime instead.
//! 2. The platform's bare library name, handed to the OS loader search path.
//!    Reached only when no explicit path was given.
//!
//! A caller that wants neither can name a file directly with
//! [`Runtime::load_from`].
//!
//! Whichever candidate wins, the *requested* string is not what gets reported.
//! As soon as the image is mapped the OS is asked which file backs it, and that
//! answer is what [`Runtime::path`] and every [`LoadError`] carry. It matters
//! most in exactly the case where the requested string says least: a bare
//! `onnxruntime.dll` resolved off the search path is reported as the file the OS
//! picked, not as the two words that were handed to it.

use std::ffi::CStr;
use std::fmt;
use std::path::{Path, PathBuf};
use std::ptr::NonNull;
use std::sync::{Mutex, OnceLock};

use libloading::{Library, Symbol};

use crate::{ORT_API_VERSION, OrtApi, OrtApiBase};

/// Name of the environment variable naming an explicit library to load.
pub const ORT_DYLIB_PATH_ENV: &str = "ORT_DYLIB_PATH";

/// The symbol that bootstraps the entire C API. The trailing NUL is required by
/// `Library::get`, which passes the bytes straight to the platform loader.
const ENTRY_SYMBOL: &[u8] = b"OrtGetApiBase\0";

/// Everything that can go wrong between "no runtime yet" and "a usable vtable".
///
/// Every variant names the file it is talking about, because "ONNX Runtime failed
/// to load" without a path is exactly the report that let the wrong DLL win for
/// so long.
#[derive(Debug)]
pub enum LoadError {
    /// No candidate could be opened. Lists every path that was attempted.
    NotFound { tried: Vec<PathBuf> },
    /// A candidate existed but the OS refused to load it.
    Dlopen {
        path: PathBuf,
        source: libloading::Error,
    },
    /// The library loaded but does not export the symbol named here, so it is
    /// not an ONNX Runtime (or not one this crate understands).
    MissingSymbol { path: PathBuf, symbol: &'static str },
    /// `OrtGetApiBase` returned NULL, which the C API never documents as legal.
    NullApiBase { path: PathBuf },
    /// The runtime cannot serve the C API version this crate was generated
    /// against. `available` is the highest version it *does* serve, when one
    /// could be determined.
    ApiVersion {
        required: u32,
        available: Option<u32>,
        path: PathBuf,
    },
}

impl fmt::Display for LoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LoadError::NotFound { tried } => {
                write!(f, "no ONNX Runtime library could be loaded. Tried: ")?;
                for (i, p) in tried.iter().enumerate() {
                    if i > 0 {
                        write!(f, ", ")?;
                    }
                    write!(f, "{}", p.display())?;
                }
                write!(
                    f,
                    ". Set {ORT_DYLIB_PATH_ENV} to the full path of an ONNX Runtime \
                     shared library."
                )
            }
            LoadError::Dlopen { path, source } => {
                write!(f, "failed to load {}: {source}", path.display())
            }
            LoadError::MissingSymbol { path, symbol } => write!(
                f,
                "{} exports no {symbol}; it is not an ONNX Runtime library",
                path.display()
            ),
            LoadError::NullApiBase { path } => {
                write!(f, "{} returned a null OrtApiBase", path.display())
            }
            LoadError::ApiVersion {
                required,
                available,
                path,
            } => match available {
                Some(v) => write!(
                    f,
                    "{} serves ONNX Runtime C API v{v}, but this build requires v{required}. \
                     Install an ONNX Runtime that serves C API v{required} or newer.",
                    path.display()
                ),
                None => write!(
                    f,
                    "{} does not serve ONNX Runtime C API v{required} and reports no \
                     supported version at all",
                    path.display()
                ),
            },
        }
    }
}

impl std::error::Error for LoadError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            LoadError::Dlopen { source, .. } => Some(source),
            _ => None,
        }
    }
}

/// Where the path reported by [`Runtime::path`] came from.
///
/// The two cases stay distinguishable at run time on purpose. A loader that
/// cannot say *which* file it mapped is the failure this crate exists to
/// prevent, so "the OS told us" and "we are only repeating what we asked for"
/// must never look alike to a caller.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PathSource {
    /// The operating system was asked which file backs the mapped image, and
    /// answered. The path is absolute and names the file that is executing.
    Os,
    /// The operating system could not be asked, or refused to answer, so the
    /// path is only the string that was handed to the loader. It may be a bare
    /// library name that the OS resolved from somewhere else entirely.
    Requested,
}

#[cfg(windows)]
mod win {
    use std::ffi::OsString;
    use std::io;
    use std::os::windows::ffi::OsStringExt;
    use std::path::PathBuf;

    // Declared by hand rather than pulled in as a `windows-sys` dependency.
    // `GetModuleFileNameW` is a kernel32 symbol, not an ONNX Runtime one, so
    // this does not touch the invariant that every ORT entry point arrives
    // through the vtable -- and a whole dependency tree to reach one stable
    // Win32 call would be a poor trade. The signature is from <libloaderapi.h>:
    //
    //   DWORD GetModuleFileNameW(HMODULE hModule, LPWSTR lpFilename, DWORD nSize);
    //
    // `HMODULE` is a pointer-sized handle; `isize` is its representation here
    // and is exactly what `libloading::os::windows::Library::into_raw` returns
    // for the pinned libloading 0.8.9, where `HMODULE` is a private `isize`
    // alias. That alias carries no published stability contract, so the
    // agreement is not guaranteed by construction -- it is an agreement that
    // holds and that this crate depends on. It is safe to depend on only because
    // a change would be a type error at the `into_raw` call site below, i.e. a
    // compile failure, never a silently mis-sized handle.
    // `unsafe extern` rather than a bare `extern`: from edition 2024 the block
    // itself must be marked unsafe, because declaring a foreign signature is
    // where the ABI claim is made and getting it wrong is unsound at every call
    // site. The spelling is accepted in every edition from Rust 1.82 on, so it
    // is not an edition-2024-only construct.
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetModuleFileNameW(module: isize, filename: *mut u16, size: u32) -> u32;
    }

    /// The longest path Windows can hand back, in UTF-16 code units: a
    /// `\\?\`-prefixed path tops out at 32767 characters. The retry loop stops
    /// growing here instead of doubling forever if the API ever misbehaves.
    const MAX_WIDE_PATH: usize = 32768;

    /// Ask Windows which file backs the image mapped at `module`.
    ///
    /// # Safety of the retry
    ///
    /// `GetModuleFileNameW` does **not** report how much room it needed. On a
    /// short buffer it copies as much as fits, NUL-terminates inside the buffer,
    /// returns `nSize`, and sets `ERROR_INSUFFICIENT_BUFFER`. Accepting that
    /// return would silently hand back half a path -- a wrong answer dressed as
    /// a right one, which is the one outcome this whole module exists to avoid.
    /// So `len == cap` is treated as truncation and the buffer is grown.
    pub(super) fn module_file_name(module: isize) -> io::Result<PathBuf> {
        // MAX_PATH covers essentially every real install; growth is the rare case.
        let mut cap = 260usize;
        loop {
            let mut buf = vec![0u16; cap];
            // SAFETY: `module` is a live `HMODULE` -- the caller obtained it
            // from `Library::into_raw` on a library that loaded successfully and
            // has not been freed. `buf` is a writable allocation of exactly
            // `cap` `u16`s and `cap` is what is passed as the size, so the call
            // cannot write out of bounds. The return value is a length, not a
            // pointer, so nothing is dereferenced here.
            let len = unsafe { GetModuleFileNameW(module, buf.as_mut_ptr(), cap as u32) } as usize;
            if len == 0 {
                return Err(io::Error::last_os_error());
            }
            if len < cap {
                buf.truncate(len);
                return Ok(PathBuf::from(OsString::from_wide(&buf)));
            }
            if cap >= MAX_WIDE_PATH {
                return Err(io::Error::other(format!(
                    "GetModuleFileNameW is still truncating at {} UTF-16 code units",
                    cap
                )));
            }
            cap = (cap * 2).min(MAX_WIDE_PATH);
        }
    }
}

/// Ask the OS which file it actually mapped, falling back to the requested name.
///
/// The `Library` goes in and comes back out because `libloading` exposes its
/// raw handle only through a consuming `into_raw`. Nothing is unloaded in
/// between: `into_raw` *forgets* the wrapper rather than calling `FreeLibrary`,
/// and `from_raw` re-adopts the very same handle, so the image stays mapped
/// across the round trip and the returned `Library` still owns it.
#[cfg(windows)]
fn resolve_loaded_path(library: Library, requested: &Path) -> (Library, PathBuf, PathSource) {
    use libloading::os::windows::Library as WindowsLibrary;

    let native: WindowsLibrary = library.into();
    let handle = native.into_raw();
    let resolved = win::module_file_name(handle);
    // SAFETY: `handle` is exactly what `into_raw` returned for a library that
    // loaded successfully and has not been freed -- `into_raw` forgets the
    // wrapper instead of unloading, and nothing between there and here can free
    // it. That is precisely the precondition `from_raw` documents.
    let library = Library::from(unsafe { WindowsLibrary::from_raw(handle) });

    match resolved {
        Ok(path) => (library, path, PathSource::Os),
        Err(e) => {
            // Visible, not silent. Knowing less is better than not loading, so
            // the load continues -- but "we do not know which file this is" must
            // not read like an ordinary success, hence a line on stderr as well
            // as the `PathSource::Requested` marker a caller can test.
            eprintln!(
                "warning: loaded {} but could not ask Windows which file it mapped ({}); \
                 reporting the requested name instead",
                requested.display(),
                e
            );
            (library, requested.to_path_buf(), PathSource::Requested)
        }
    }
}

/// Non-Windows resolution is deferred by decision, not blocked: this project
/// finishes Windows first. `dladdr`/`dlinfo` is the POSIX equivalent and belongs
/// with the platform work. Until then the requested name is reported and
/// **marked** as such, rather than being passed off as the resolved file.
#[cfg(not(windows))]
fn resolve_loaded_path(library: Library, requested: &Path) -> (Library, PathBuf, PathSource) {
    (library, requested.to_path_buf(), PathSource::Requested)
}

/// A pointer to ONNX Runtime's own `OrtApi` vtable, living inside a loaded
/// library image.
///
/// This exists only to carry the `Send`/`Sync` justification on the one field
/// that needs it. Putting the `unsafe impl`s here rather than on [`Runtime`]
/// keeps `Runtime`'s auto-trait derivation intact, so a future field that is
/// genuinely not thread-safe still fails to compile instead of being silently
/// covered by a blanket `unsafe impl` written for something else.
#[derive(Debug, Clone, Copy)]
struct ApiPtr(NonNull<OrtApi>);

// SAFETY: the pointee is ONNX Runtime's own statically-allocated `OrtApi`
// table. It is a table of function pointers that ORT fills in once, before
// `OrtGetApiBase` can return, and never mutates afterwards -- the C API hands
// the same `const OrtApi*` to every caller on every thread by design. Moving or
// sharing a pointer to immutable, never-deallocated data across threads cannot
// race, so both `Send` and `Sync` hold. (The pointer's *validity* is a separate
// concern, and is guaranteed by `Runtime` keeping the `Library` alive; see
// `Runtime::api`.)
unsafe impl Send for ApiPtr {}
// SAFETY: as above.
unsafe impl Sync for ApiPtr {}

/// A loaded ONNX Runtime, together with its API table.
pub struct Runtime {
    /// Points into `_library`'s mapped image. Never dereferenced except through
    /// [`Runtime::api`], which bounds the resulting borrow by `&self` and hence
    /// by the lifetime of `library`.
    api: ApiPtr,
    version: String,
    path: PathBuf,
    path_source: PathSource,
    /// Held purely for its liveness effect: while this `Library` is alive the
    /// image stays mapped, which is the entire reason `api` is safe to
    /// dereference. Never read, hence the underscore. Declared last so that,
    /// when a `Runtime` is dropped, the image is unmapped only after every
    /// other field is gone (fields drop in declaration order).
    _library: Library,
}

impl fmt::Debug for Runtime {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Runtime")
            .field("path", &self.path)
            // Printed, not hidden: a `Runtime` whose path is only what was asked
            // for must not debug-print like one whose path the OS confirmed.
            .field("path_source", &self.path_source)
            .field("version", &self.version)
            .finish_non_exhaustive()
    }
}

impl Runtime {
    /// The API table.
    ///
    /// The returned borrow is deliberately tied to `&self` and **not** to
    /// `'static`. The table lives inside the loaded image, and dropping the
    /// `Runtime` unmaps that image, so a `&'static OrtApi` handed out from an
    /// owned `Runtime` would be a use-after-unload waiting to happen:
    ///
    /// ```ignore
    /// let rt = Runtime::load_from(path)?;
    /// let api = rt.api();
    /// drop(rt);                 // image unmapped
    /// (api.CreateEnv.unwrap())(...);  // <- rejected at compile time
    /// ```
    ///
    /// Callers who want a `&'static OrtApi` should go through [`runtime()`],
    /// which yields a `&'static Runtime`; reborrowing that gives a `'static`
    /// API reference for free, and correctly, because the process-wide
    /// `Runtime` is never dropped.
    pub fn api(&self) -> &OrtApi {
        // SAFETY: `self.api` came from `OrtApiBase::GetApi`, was checked
        // non-null, and points into the image held open by `self._library`.
        // `self._library` is a field of `self`, so the image is still mapped for
        // the whole of this borrow; ORT never mutates the table after handing
        // it out, so a shared reference is sound.
        unsafe { self.api.0.as_ref() }
    }

    /// The version string the runtime reports, e.g. `"1.28.0"`.
    ///
    /// This comes from the runtime itself via `OrtApiBase::GetVersionString`,
    /// not from anything recorded at build time -- which is the point.
    pub fn version(&self) -> &str {
        &self.version
    }

    /// The library file that was actually loaded, as reported by the OS.
    ///
    /// This is the file the process is executing, not the string that was asked
    /// for. The two differ whenever the OS search path does the choosing -- a
    /// bare `onnxruntime.dll` may be answered from `C:\Windows\System32`, from
    /// the application directory, or from anywhere on `PATH` -- and that is the
    /// case where "which runtime am I running?" is both hardest to answer and
    /// most worth answering.
    ///
    /// If the OS could not be asked, this falls back to the requested string and
    /// [`path_source`](Self::path_source) says so.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Whether [`path`](Self::path) is the OS's answer or merely the request.
    ///
    /// [`PathSource::Requested`] means the resolution failed and the path is a
    /// best effort; it is never the normal outcome on Windows.
    pub fn path_source(&self) -> PathSource {
        self.path_source
    }

    /// Load a specific library file. Does not consult the environment.
    pub fn load_from(path: &Path) -> Result<Runtime, LoadError> {
        Self::load_with_api_version(path, ORT_API_VERSION)
    }

    /// Load `path` and demand that it serve C API version `required`.
    ///
    /// `required` is a parameter rather than a hard-coded `ORT_API_VERSION` for
    /// one reason: it makes the version floor testable against a runtime that
    /// is *newer* than the floor. Asking a v28 runtime for v29 exercises exactly
    /// the same refusal path as asking a v17 runtime for v28, without needing an
    /// obsolete binary on disk. See the unit tests at the bottom of this file.
    fn load_with_api_version(path: &Path, required: u32) -> Result<Runtime, LoadError> {
        // SAFETY: loading an arbitrary library runs its initialisers, so this is
        // only as safe as the path the caller chose -- the same trust level as
        // linking against it would be. No Rust invariant is at stake here beyond
        // that; `Library::new` itself performs no unchecked reads.
        let library = unsafe { Library::new(path) }.map_err(|source| LoadError::Dlopen {
            // The one error that keeps the REQUESTED string: nothing was mapped,
            // so there is no file to name -- "what we asked for" is the whole
            // fact being reported.
            path: path.to_path_buf(),
            source,
        })?;

        // From here on, `path` is the file the OS says it mapped. Every error
        // below therefore names the real file rather than the request, which is
        // what turns "onnxruntime.dll serves C API v17" into a message that says
        // WHICH onnxruntime.dll.
        let (library, resolved, path_source) = resolve_loaded_path(library, path);
        let path: &Path = &resolved;

        // SAFETY: the signature matches onnxruntime_c_api.h:
        //   ORT_EXPORT const OrtApiBase* ORT_API_CALL OrtGetApiBase(void) NO_EXCEPTION;
        // `ORT_API_CALL` is `__stdcall` on Windows, which is what `extern
        // "system"` selects: it lowers to the C ABI on x86_64-windows (where
        // `__stdcall` is a no-op) and to stdcall on i686, so one spelling is
        // correct on every Windows target. Getting this wrong would be caught
        // here as a mismatched stack, not silently -- but it is not wrong.
        // `library` outlives `entry` (the `Symbol` borrows it), so the symbol
        // address stays valid for the call below.
        let entry: Symbol<unsafe extern "system" fn() -> *const OrtApiBase> =
            unsafe { library.get(ENTRY_SYMBOL) }.map_err(|_| LoadError::MissingSymbol {
                path: path.to_path_buf(),
                symbol: "OrtGetApiBase",
            })?;

        // SAFETY: `entry` is a live symbol in a still-loaded library and takes no
        // arguments. ONNX Runtime documents `OrtGetApiBase` as callable before
        // any other initialisation, so there is no ordering precondition to
        // violate.
        let base: *const OrtApiBase = unsafe { entry() };
        if base.is_null() {
            return Err(LoadError::NullApiBase {
                path: path.to_path_buf(),
            });
        }
        // SAFETY: checked non-null just above; it points at ORT's own static
        // `OrtApiBase` inside the image `library` holds open, and the borrow
        // below does not outlive this function.
        let base: &OrtApiBase = unsafe { &*base };

        let get_api = base.GetApi.ok_or_else(|| LoadError::MissingSymbol {
            path: path.to_path_buf(),
            symbol: "OrtApiBase::GetApi",
        })?;
        let get_version = base
            .GetVersionString
            .ok_or_else(|| LoadError::MissingSymbol {
                path: path.to_path_buf(),
                symbol: "OrtApiBase::GetVersionString",
            })?;

        // Ask the runtime what it is BEFORE deciding whether to accept it, so a
        // rejection can quote the version the user actually has installed.
        // SAFETY: `get_version` is a non-null function pointer read out of ORT's
        // own vtable, takes no arguments, and returns either NULL or a
        // NUL-terminated UTF-8 string that ORT owns for the life of the image
        // (the header says explicitly: do not deallocate). We copy it before
        // returning, so nothing borrows ORT's buffer afterwards.
        let version = unsafe {
            let p = get_version();
            if p.is_null() {
                String::from("<unknown>")
            } else {
                CStr::from_ptr(p).to_string_lossy().into_owned()
            }
        };

        // Hard floor. These bindings describe 424 vtable members as of v28. An
        // older runtime returns a SHORTER table, and reading a member past its
        // end is undefined behaviour that would surface as a jump to garbage,
        // not as an error. So a runtime that will not serve `required` is
        // refused outright -- never accepted "as far as it goes".
        //
        // A NEWER runtime is fine: the C API only ever appends, so its table is
        // a superset and our 424-member view is a valid prefix of it.
        //
        // SAFETY: `get_api` is a non-null function pointer from ORT's own
        // vtable, called with the `u32` version argument its signature declares.
        // The result is only tested for null here, never dereferenced.
        let api_ptr = unsafe { get_api(required) };

        let Some(api) = NonNull::new(api_ptr.cast_mut()) else {
            // Walk down to find what this runtime *can* serve, purely to make the
            // error actionable. `GetApi` is a range check inside ORT -- non-null
            // for `1..=N` -- so the first hit walking down from `required` is N.
            let mut available = None;
            for v in (1..required).rev() {
                // SAFETY: as above -- null-tested only, never dereferenced.
                if !unsafe { get_api(v) }.is_null() {
                    available = Some(v);
                    break;
                }
            }
            return Err(LoadError::ApiVersion {
                required,
                available,
                path: path.to_path_buf(),
            });
        };

        Ok(Runtime {
            api: ApiPtr(api),
            version,
            path: resolved,
            path_source,
            _library: library,
        })
    }
}

/// The process-wide runtime. `OnceLock` never drops its contents, which is what
/// makes the `&'static Runtime` handed out by [`runtime()`] -- and therefore the
/// `&'static OrtApi` reborrowed from it -- genuinely valid for the process.
static RUNTIME: OnceLock<Runtime> = OnceLock::new();

/// Serialises the *fallible* part of initialisation. `OnceLock::get_or_init`
/// cannot host a closure that fails, so the load happens under this lock and
/// only the successful result is published.
static INIT_LOCK: Mutex<()> = Mutex::new(());

/// A library the loader will try, together with how it came to be tried.
///
/// The distinction is load-bearing, not bookkeeping: a candidate the user named
/// outright and a candidate we guessed at must fail differently. See
/// [`load_first_available`].
#[derive(Debug, Clone)]
struct Candidate {
    path: PathBuf,
    /// True only for a path the caller named outright, i.e. `ORT_DYLIB_PATH`.
    explicit: bool,
}

/// Candidate library paths, in priority order. Explicit beats implicit.
///
/// The design doc (section 4.2) lists four sources. Two are implemented here --
/// `ORT_DYLIB_PATH` and the OS search path. The third, a caller-registered path,
/// is served by the public [`Runtime::load_from`]. The fourth, a copy downloaded
/// into `OUT_DIR` by `build.rs`, is deliberately NOT implemented: this plan
/// removed downloading from `build.rs` entirely, and reintroducing it belongs
/// with the execution-provider work where multiple packages must be selected.
fn candidates() -> Vec<Candidate> {
    let mut out = Vec::new();
    if let Ok(p) = std::env::var(ORT_DYLIB_PATH_ENV) {
        if !p.is_empty() {
            out.push(Candidate {
                path: PathBuf::from(p),
                explicit: true,
            });
        }
    }
    // Bare name: hands resolution to the OS loader search path. Implicit, so a
    // failure here is allowed to fall through to the next candidate -- there is
    // no next candidate today, but the ordering rule is the point.
    out.push(Candidate {
        path: PathBuf::from(if cfg!(windows) {
            "onnxruntime.dll"
        } else if cfg!(target_os = "macos") {
            "libonnxruntime.dylib"
        } else {
            "libonnxruntime.so"
        }),
        explicit: false,
    });
    out
}

/// Try each candidate in order and return the first runtime that loads.
///
/// Split out of [`runtime()`] so the resolution policy can be exercised against
/// a candidate list the test chooses, rather than only against whatever this
/// machine's environment and search path happen to offer. `runtime()` adds the
/// process-wide caching and nothing else.
fn load_first_available(candidates: &[Candidate]) -> Result<Runtime, LoadError> {
    let mut last: Option<LoadError> = None;
    for candidate in candidates {
        match Runtime::load_from(&candidate.path) {
            Ok(rt) => return Ok(rt),
            // A version mismatch is a definitive answer about a library that IS
            // ONNX Runtime, not a reason to keep looking for another one.
            Err(e @ LoadError::ApiVersion { .. }) => return Err(e),
            // An explicit request that cannot be honoured is an error, not an
            // invitation to guess. Naming a file and then silently loading a
            // DIFFERENT one is the precise failure this loader exists to
            // prevent -- it is how this crate came to link ONNX Runtime 1.8.1
            // and execute the system's 1.17 DLL. So `ORT_DYLIB_PATH` is
            // authoritative: if it is set and its library will not load, that
            // is the answer, whatever the reason. The bare name is a fallback
            // only for a caller who expressed no preference at all.
            Err(e) if candidate.explicit => return Err(e),
            Err(e) => last = Some(e),
        }
    }
    Err(match last {
        // Every candidate simply failed to open: report the whole list, which is
        // more useful than the last OS error on its own.
        Some(LoadError::Dlopen { .. }) | None => LoadError::NotFound {
            tried: candidates.iter().map(|c| c.path.clone()).collect(),
        },
        // Something more specific happened (a library loaded but was not ORT);
        // that diagnosis beats "not found".
        //
        // KNOWN LIMITATION, stated rather than implied: `last` keeps only the
        // MOST RECENT implicit failure, not the most specific one. So a
        // `MissingSymbol` or `NullApiBase` from an earlier implicit candidate is
        // overwritten by a later `Dlopen` and this arm never sees it -- the
        // report degrades to `NotFound`, losing the better diagnosis. That
        // cannot happen today, because there is exactly one implicit candidate
        // (the bare name) and an explicit failure returns immediately above. It
        // becomes reachable the moment spec section 4.2's additional resolution
        // sources land, and the fix then is to rank the retained error rather
        // than to keep the last one. Tracked in docs/BACKLOG.md (BL-001).
        Some(other) => other,
    })
}

/// The process-wide runtime, loaded on first use.
///
/// A failure is not cached: fixing `ORT_DYLIB_PATH` and calling again works.
/// A success is cached forever and never dropped, which is what lets callers
/// reborrow a `&'static OrtApi` out of the returned reference.
pub fn runtime() -> Result<&'static Runtime, LoadError> {
    if let Some(rt) = RUNTIME.get() {
        return Ok(rt);
    }
    // A poisoned lock here means some other thread panicked mid-load. The data
    // it guards is `()`, so there is no corrupt state to inherit; recovering is
    // strictly better than turning someone else's panic into ours.
    let _guard = INIT_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(rt) = RUNTIME.get() {
        return Ok(rt);
    }

    let rt = load_first_available(&candidates())?;
    Ok(RUNTIME.get_or_init(|| rt))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The real ONNX Runtime to test against, or a loud failure.
    fn real_runtime_path() -> PathBuf {
        match std::env::var(ORT_DYLIB_PATH_ENV) {
            Ok(p) if !p.is_empty() => PathBuf::from(p),
            // Positional argument rather than an inline `{ORT_DYLIB_PATH_ENV}`
            // capture. Inline captures work from edition 2021 on, so this is now
            // style rather than necessity -- it is kept because the surrounding
            // messages are all positional and a mix reads worse than either.
            _ => panic!(
                "{} is not set. Run scripts/fetch-ort-runtime.ps1 and point \
                 the variable at the onnxruntime.dll it unpacks.",
                ORT_DYLIB_PATH_ENV
            ),
        }
    }

    /// Do two paths name the same file on disk?
    ///
    /// Used instead of string equality because `path()` is now whatever the OS
    /// reports, while the string that was *requested* may be any other spelling
    /// of the same file -- mixed separators (Cargo's `[env]` `relative = true`
    /// produces `D:\repo\third_party/runtime/...`), a different case, a `..`, a
    /// symlink. The assertion being made is unchanged -- "this is the very file
    /// we asked for" -- but it is now file identity rather than byte equality,
    /// which is what those assertions always meant.
    fn same_file(a: &Path, b: &Path) -> bool {
        match (std::fs::canonicalize(a), std::fs::canonicalize(b)) {
            (Ok(a), Ok(b)) => a == b,
            _ => false,
        }
    }

    /// The floor is the whole point of this module, so it gets tested against a
    /// real runtime rather than a mock.
    ///
    /// We cannot ship an obsolete ONNX Runtime just to watch it be rejected, so
    /// the test moves the floor instead of the runtime: it demands C API v29
    /// from a v28 library. That is the identical code path a v28 build takes
    /// against a v17 library -- `GetApi(required)` returns NULL, the downward
    /// probe finds the highest version the library does serve, and the load is
    /// refused with both numbers named.
    #[test]
    fn refuses_a_runtime_that_cannot_serve_the_required_api_version() {
        let path = real_runtime_path();
        let err = Runtime::load_with_api_version(&path, ORT_API_VERSION + 1)
            .expect_err("a runtime that cannot serve the required API version must be refused");

        match err {
            LoadError::ApiVersion {
                required,
                available,
                path: reported,
            } => {
                assert_eq!(required, ORT_API_VERSION + 1);
                assert_eq!(
                    available,
                    Some(ORT_API_VERSION),
                    "the downward probe must report the version the runtime actually serves"
                );
                assert!(
                    reported.is_absolute(),
                    "the error must name a RESOLVED file, not a bare candidate, got: {}",
                    reported.display()
                );
                assert!(
                    same_file(&reported, &path),
                    "the error must name the file it refused; reported {}, asked for {}",
                    reported.display(),
                    path.display()
                );
            }
            other => panic!("expected LoadError::ApiVersion, got {:?}", other),
        }
    }

    /// The refusal message has to be usable by someone who has never read this
    /// file: it must name the file, what it serves, and what is needed.
    #[test]
    fn the_version_refusal_message_names_both_versions_and_the_file() {
        let path = real_runtime_path();
        let msg = Runtime::load_with_api_version(&path, ORT_API_VERSION + 1)
            .expect_err("must be refused")
            .to_string();

        assert!(
            msg.contains(&format!("v{}", ORT_API_VERSION)),
            "message must name the version served, got: {}",
            msg
        );
        assert!(
            msg.contains(&format!("v{}", ORT_API_VERSION + 1)),
            "message must name the version required, got: {}",
            msg
        );
        assert!(
            msg.contains("onnxruntime"),
            "message must name the file, got: {}",
            msg
        );
    }

    /// The same library asked for the version it *does* serve must load. Without
    /// this, the test above could pass because `load_with_api_version` rejects
    /// everything.
    #[test]
    fn accepts_the_api_version_the_runtime_serves() {
        let path = real_runtime_path();
        let rt = Runtime::load_with_api_version(&path, ORT_API_VERSION)
            .expect("the vendored runtime serves the compiled API version");
        assert!(
            same_file(rt.path(), &path),
            "loaded a different file than requested; reported {}, asked for {}",
            rt.path().display(),
            path.display()
        );
        assert_eq!(
            rt.path_source(),
            PathSource::Os,
            "the path must be the OS's answer, not a repeat of the request"
        );
        assert!(rt.api().CreateEnv.is_some());
    }

    /// `ORT_DYLIB_PATH` is authoritative. If the file it names will not load,
    /// that is the answer -- the loader must not quietly go and find some other
    /// ONNX Runtime, because loading a different library than the one that was
    /// asked for is the exact failure this crate exists to prevent.
    ///
    /// The list here puts a runtime that genuinely loads *second*, so a pass
    /// cannot come from "nothing would have loaded anyway", and then re-runs the
    /// identical list with only the `explicit` flag flipped. The two halves
    /// isolate the flag as the cause: same paths, same order, opposite outcome.
    #[test]
    fn an_explicit_candidate_that_fails_is_final_and_the_fallback_is_not_tried() {
        let bogus = PathBuf::from("Z:/definitely/not/here/explicit-onnxruntime.dll");
        let real = real_runtime_path();

        let err = load_first_available(&[
            Candidate {
                path: bogus.clone(),
                explicit: true,
            },
            Candidate {
                path: real.clone(),
                explicit: false,
            },
        ])
        .expect_err("an explicitly named library that will not load must end the search");

        match &err {
            LoadError::Dlopen { path, .. } => assert_eq!(
                path, &bogus,
                "the error must name the file that was explicitly requested"
            ),
            other => panic!("expected Dlopen naming the explicit path, got {:?}", other),
        }

        let msg = err.to_string();
        assert!(
            msg.contains("explicit-onnxruntime.dll"),
            "the message must name the explicitly requested file, got: {}",
            msg
        );

        // Same paths, same order, only `explicit` flipped: the fallback IS tried
        // now and the real runtime loads. So the refusal above came from the
        // explicit marker, not from the fallback being unloadable.
        let rt = load_first_available(&[
            Candidate {
                path: bogus,
                explicit: false,
            },
            Candidate {
                path: real.clone(),
                explicit: false,
            },
        ])
        .expect("an IMPLICIT candidate that fails must still fall through to the next");
        assert!(
            same_file(rt.path(), &real),
            "the fallback loaded the wrong file: reported {}, expected {}",
            rt.path().display(),
            real.display()
        );
    }

    /// `LoadError::NotFound` and its list-every-path `Display` arm, exercised for
    /// real rather than asserted about.
    ///
    /// This is the "no ONNX Runtime anywhere" report: no explicit path was set,
    /// so nothing is authoritative, and the OS search came up empty too. It
    /// cannot be reproduced by pointing `ORT_DYLIB_PATH` at nothing (that is now
    /// a definitive `Dlopen`) nor on a machine that has *any* `onnxruntime.dll`
    /// on its search path -- which is why the candidate list is supplied here
    /// instead of being taken from the environment.
    #[test]
    fn a_candidate_list_where_nothing_opens_reports_every_path_it_tried() {
        let first = PathBuf::from("Z:/definitely/not/here/first-onnxruntime.dll");
        let second = PathBuf::from("Z:/definitely/not/here/second-onnxruntime.dll");

        let err = load_first_available(&[
            Candidate {
                path: first.clone(),
                explicit: false,
            },
            Candidate {
                path: second.clone(),
                explicit: false,
            },
        ])
        .expect_err("a candidate list where nothing opens must fail");

        match &err {
            LoadError::NotFound { tried } => assert_eq!(
                tried,
                &vec![first, second],
                "NotFound must list every candidate, in the order they were tried"
            ),
            other => panic!("expected NotFound, got {:?}", other),
        }

        let msg = err.to_string();
        assert!(
            msg.contains("first-onnxruntime.dll") && msg.contains("second-onnxruntime.dll"),
            "the message must name every path that was tried, got: {}",
            msg
        );
        assert!(
            msg.contains(", "),
            "multiple candidates must be separated, got: {}",
            msg
        );
        assert!(
            msg.contains(ORT_DYLIB_PATH_ENV),
            "the message must say how to fix it, got: {}",
            msg
        );
    }

    /// The mechanism behind [`Runtime::path`], tested without ONNX Runtime at
    /// all: hand the OS a BARE library name, let it search, and check that what
    /// comes back is the file it chose rather than the two words it was given.
    ///
    /// `kernel32.dll` is the ideal subject -- always present, always loadable,
    /// never in the current directory, so the name genuinely has to be resolved
    /// by the OS -- and it needs no environment variable, so this test runs even
    /// on a machine with no ONNX Runtime.
    #[test]
    #[cfg(windows)]
    fn a_bare_name_resolves_to_the_file_the_os_mapped() {
        let bare = Path::new("kernel32.dll");
        // SAFETY: `kernel32.dll` is already mapped into every Windows process
        // before any Rust code runs, so this cannot execute a new initialiser;
        // it only bumps a reference count on a system library.
        let library = unsafe { Library::new(bare) }.expect("kernel32.dll must load on Windows");

        let (_library, resolved, source) = resolve_loaded_path(library, bare);

        assert_eq!(source, PathSource::Os, "the OS must have answered");
        assert_ne!(resolved, bare, "the bare name must not be echoed back");
        assert!(
            resolved.is_absolute(),
            "expected an absolute path, got: {}",
            resolved.display()
        );
        assert!(
            resolved.exists(),
            "the resolved path must name a real file, got: {}",
            resolved.display()
        );
        assert_eq!(
            resolved
                .file_name()
                .expect("a resolved path has a file name")
                .to_string_lossy()
                .to_lowercase(),
            "kernel32.dll",
            "resolved the wrong file: {}",
            resolved.display()
        );
    }
}
