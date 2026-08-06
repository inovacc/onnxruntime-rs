//! Module containing environment types

use std::{
    ffi::CString,
    sync::{Arc, Mutex, atomic::AtomicPtr},
};

use lazy_static::lazy_static;
use tracing::{debug, error, warn};

use onnxruntime_sys as sys;

use crate::{
    LoggingLevel, api,
    error::{OrtError, Result, status_to_result},
    onnxruntime::custom_logger,
    session::SessionBuilder,
};

lazy_static! {
    static ref G_ENV: Arc<Mutex<EnvironmentSingleton>> =
        Arc::new(Mutex::new(EnvironmentSingleton {
            name: String::from("uninitialized"),
            env_ptr: AtomicPtr::new(std::ptr::null_mut()),
        }));
}

#[derive(Debug)]
struct EnvironmentSingleton {
    name: String,
    env_ptr: AtomicPtr<sys::OrtEnv>,
}

/// An [`Environment`](session/struct.Environment.html) is the main entry point of the ONNX Runtime.
///
/// Only one ONNX environment can be created per process. The `onnxruntime` crate
/// uses a singleton (through `lazy_static!()`) to enforce this.
///
/// Once an environment is created, a [`Session`](../session/struct.Session.html)
/// can be obtained from it.
///
/// **NOTE**: While the [`Environment`](environment/struct.Environment.html) constructor takes a `name` parameter
/// to name the environment, only the first name will be considered if many environments
/// are created.
///
/// # Example
///
/// ```no_run
/// # use std::error::Error;
/// # use onnxruntime::{environment::Environment, LoggingLevel};
/// # fn main() -> Result<(), Box<dyn Error>> {
/// let environment = Environment::builder()
///     .with_name("test")
///     .with_log_level(LoggingLevel::Verbose)
///     .build()?;
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct Environment {
    env: Arc<Mutex<EnvironmentSingleton>>,
}

impl Environment {
    /// Create a new environment builder using default values
    /// (name: `default`, log level: [LoggingLevel::Warning](../enum.LoggingLevel.html#variant.Warning))
    pub fn builder() -> EnvBuilder {
        EnvBuilder {
            name: "default".into(),
            log_level: LoggingLevel::Warning,
        }
    }

    /// Return the name of the current environment
    pub fn name(&self) -> String {
        self.env.lock().unwrap().name.to_string()
    }

    pub(crate) fn env_ptr(&self) -> *const sys::OrtEnv {
        *self.env.lock().unwrap().env_ptr.get_mut()
    }

    #[tracing::instrument]
    fn new(name: String, log_level: LoggingLevel) -> Result<Environment> {
        // NOTE: Because 'G_ENV' is a lazy_static, locking it will, initially, create
        //      a new Arc<Mutex<EnvironmentSingleton>> with a strong count of 1.
        //      Cloning it to embed it inside the 'Environment' to return
        //      will thus increase the strong count to 2.
        let mut environment_guard = G_ENV
            .lock()
            .expect("Failed to acquire lock: another thread panicked?");
        let g_env_ptr = environment_guard.env_ptr.get_mut();
        if g_env_ptr.is_null() {
            debug!("Environment not yet initialized, creating a new one.");

            let mut env_ptr: *mut sys::OrtEnv = std::ptr::null_mut();

            let logging_function: sys::OrtLoggingFunction = Some(custom_logger);
            // FIXME: What should go here?
            let logger_param: *mut std::ffi::c_void = std::ptr::null_mut();

            let cname = CString::new(name.clone()).unwrap();

            let create_env_with_custom_logger = api()?.CreateEnvWithCustomLogger.unwrap();
            let status = {
                // SAFETY: `custom_logger` is declared through `extern_system_fn!`
                // with exactly the signature `OrtLoggingFunction` names, and it
                // is a `'static` item, so the pointer the runtime stores stays
                // callable for as long as the environment lives -- which is the
                // whole process, since the environment is a singleton released
                // only in `Drop`. `logger_param` is null and the callback takes
                // it as `_params` without dereferencing it. `cname` is a local
                // `CString` that outlives this call, so `as_ptr()` is a valid
                // NUL-terminated string for its duration, and the runtime copies
                // the name rather than retaining the pointer. `env_ptr` is a
                // local this frame owns, borrowed uniquely, and only written to.
                unsafe {
                    create_env_with_custom_logger(
                        logging_function,
                        logger_param,
                        log_level.into(),
                        cname.as_ptr(),
                        &mut env_ptr,
                    )
                }
            };

            // SAFETY: `status` is the value `CreateEnvWithCustomLogger` just
            // returned, so it is null or an `OrtStatus` this process owns and has
            // not released, and it is not used again after ownership transfers here.
            unsafe { status_to_result(status) }.map_err(OrtError::Environment)?;

            debug!(
                env_ptr = format!("{:?}", env_ptr).as_str(),
                "Environment created."
            );

            *g_env_ptr = env_ptr;
            environment_guard.name = name;

            // NOTE: Cloning the lazy_static 'G_ENV' will increase its strong count by one.
            //       If this 'Environment' is the only one in the process, the strong count
            //       will be 2:
            //          * one lazy_static 'G_ENV'
            //          * one inside the 'Environment' returned
            Ok(Environment { env: G_ENV.clone() })
        } else {
            warn!(
                name = environment_guard.name.as_str(),
                env_ptr = format!("{:?}", environment_guard.env_ptr).as_str(),
                "Environment already initialized, reusing it.",
            );

            // NOTE: Cloning the lazy_static 'G_ENV' will increase its strong count by one.
            //       If this 'Environment' is the only one in the process, the strong count
            //       will be 2:
            //          * one lazy_static 'G_ENV'
            //          * one inside the 'Environment' returned
            Ok(Environment { env: G_ENV.clone() })
        }
    }

    /// Create a new [`SessionBuilder`](../session/struct.SessionBuilder.html)
    /// used to create a new ONNX session.
    pub fn new_session_builder(&self) -> Result<SessionBuilder> {
        SessionBuilder::new(self)
    }
}

impl Drop for Environment {
    #[tracing::instrument]
    fn drop(&mut self) {
        debug!(
            global_arc_count = Arc::strong_count(&G_ENV),
            "Dropping the Environment.",
        );

        let mut environment_guard = self
            .env
            .lock()
            .expect("Failed to acquire lock: another thread panicked?");

        // NOTE: If we drop an 'Environment' we (obviously) have _at least_
        //       one 'G_ENV' strong count (the one in the 'env' member).
        //       There is also the "original" 'G_ENV' which is a the lazy_static global.
        //       If there is no other environment, the strong count should be two and we
        //       can properly free the sys::OrtEnv pointer.
        if Arc::strong_count(&G_ENV) == 2 {
            let env_ptr: *mut sys::OrtEnv = *environment_guard.env_ptr.get_mut();

            debug!(
                global_arc_count = Arc::strong_count(&G_ENV),
                "Releasing the Environment.",
            );

            assert_ne!(env_ptr, std::ptr::null_mut());
            if env_ptr.is_null() {
                error!("Environment pointer is null, not dropping!");
            } else {
                // `drop` cannot return an error; reaching here means the
                // environment was created, so the library already loaded.
                match api() {
                    // SAFETY: `env_ptr` is the process-wide `OrtEnv`, read out
                    // of the singleton under `environment_guard` and checked
                    // non-null by the branch this arm sits in. The
                    // `Arc::strong_count(&G_ENV) == 2` test above means the only
                    // remaining references are this `Environment` and the
                    // `lazy_static` itself, so no other live `Environment` can
                    // still be using it; holding the mutex across the test and
                    // the release keeps another thread from creating one in
                    // between. The singleton's pointer is replaced with null
                    // immediately below, so a later `Drop` cannot release it a
                    // second time.
                    Ok(api) => unsafe { api.ReleaseEnv.unwrap()(env_ptr) },
                    Err(e) => error!(
                        "Cannot reach the ONNX Runtime API to release the environment: {}",
                        e
                    ),
                }
            }

            environment_guard.env_ptr = AtomicPtr::new(std::ptr::null_mut());
            environment_guard.name = String::from("uninitialized");
        }
    }
}

/// Struct used to build an environment [`Environment`](environment/struct.Environment.html)
///
/// This is the crate's main entry point. An environment _must_ be created
/// as the first step. An [`Environment`](environment/struct.Environment.html) can only be built
/// using `EnvBuilder` to configure it.
///
/// **NOTE**: If the same configuration method (for example [`with_name()`](struct.EnvBuilder.html#method.with_name))
/// is called multiple times, the last value will have precedence.
pub struct EnvBuilder {
    name: String,
    log_level: LoggingLevel,
}

impl EnvBuilder {
    /// Configure the environment with a given name
    ///
    /// **NOTE**: Since ONNX can only define one environment per process,
    /// creating multiple environments using multiple `EnvBuilder` will
    /// end up re-using the same environment internally; a new one will _not_
    /// be created. New parameters will be ignored.
    pub fn with_name<S>(mut self, name: S) -> EnvBuilder
    where
        S: Into<String>,
    {
        self.name = name.into();
        self
    }

    /// Configure the environment with a given log level
    ///
    /// **NOTE**: Since ONNX can only define one environment per process,
    /// creating multiple environments using multiple `EnvBuilder` will
    /// end up re-using the same environment internally; a new one will _not_
    /// be created. New parameters will be ignored.
    pub fn with_log_level(mut self, log_level: LoggingLevel) -> EnvBuilder {
        self.log_level = log_level;
        self
    }

    /// Commit the configuration to a new [`Environment`](environment/struct.Environment.html)
    pub fn build(self) -> Result<Environment> {
        Environment::new(self.name, self.log_level)
    }
}

/// The lock that serialises every test which builds an [`Environment`].
///
/// [`tests::env_is_initialized`] asserts that the process-global environment is
/// **not** initialised before it builds one, so any test elsewhere in the crate
/// that holds an `Environment` at the same time would make it fail. Unit tests
/// all run in one process, so that is a real race rather than a theoretical one.
///
/// It used to live inside `mod tests` and therefore covered only the three tests
/// in this file. It is here, `pub(crate)` and still `#[cfg(test)]`, so that a
/// unit test in another module -- `io_binding::tests`, which needs a `Session`
/// and so needs an `Environment` -- can take the same lock instead of racing.
/// Nothing about the three tests below changed; they take it exactly as before.
#[cfg(test)]
pub(crate) fn test_lock() -> std::sync::RwLockWriteGuard<'static, ()> {
    lazy_static! {
        static ref CONCURRENT_TEST_RUN: std::sync::RwLock<()> = std::sync::RwLock::new(());
    }
    // NOT `.unwrap()`. The guarded data is `()`, so there is no invariant a
    // panicking test could have left half-updated -- the only thing this lock
    // protects is *serialisation*, and a panic while holding it does not make
    // serialisation impossible for the next test. With `.unwrap()`, one
    // panicking test poisons the lock and every later unit test that builds an
    // `Environment` panics on acquisition instead of running: a single genuine
    // failure turns into a cascade of failures that say nothing about their own
    // subject, which is exactly the noise that makes a suite unreadable.
    CONCURRENT_TEST_RUN
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

#[cfg(test)]
mod tests {
    use super::*;
    use test_log::test;

    impl G_ENV {
        fn is_initialized(&self) -> bool {
            Arc::strong_count(self) >= 2
        }

        // fn name(&self) -> String {
        //     *self.lock().unwrap().name.clone()
        // }

        fn env_ptr(&self) -> *const sys::OrtEnv {
            *self.lock().unwrap().env_ptr.get_mut()
        }
    }

    #[test]
    fn env_is_initialized() {
        let _run_lock = super::test_lock();

        assert!(!G_ENV.is_initialized());
        assert_eq!(G_ENV.env_ptr(), std::ptr::null_mut());

        let env = Environment::builder()
            .with_name("env_is_initialized")
            .with_log_level(LoggingLevel::Warning)
            .build()
            .unwrap();
        assert!(G_ENV.is_initialized());
        assert_ne!(G_ENV.env_ptr(), std::ptr::null_mut());

        std::mem::drop(env);
        assert!(!G_ENV.is_initialized());
        assert_eq!(G_ENV.env_ptr(), std::ptr::null_mut());
    }

    /// Ten build-and-drop cycles in a row, each of which must produce a
    /// **fresh** environment rather than a survivor of the previous one.
    ///
    /// # What this used to assert, and why it could not hold
    ///
    /// It compared `G_ENV.env_ptr()` across iterations with `assert_ne!` -- a
    /// bet that the allocator would not hand `CreateEnvWithCustomLogger` the
    /// block the previous iteration's `ReleaseEnv` had just returned to it.
    /// Reusing a just-freed block of the right size is what an allocator is
    /// *for*, so the bet lost **13 times in 50 runs** on the development machine
    /// (`docs/BUGS.md` BUG-004, `.scripts/09-G_measure_flake_before.out.txt`);
    /// every failure printed the same address on both sides.
    ///
    /// Distinctness is not a property of this code at all, and the obvious
    /// rescue -- hold all ten environments alive at once so the allocator cannot
    /// recycle -- *inverts* the assertion rather than saving it.
    /// [`Environment`] is a process-wide singleton: a second `build()` while a
    /// first is alive takes the "already initialized, reusing it" branch of
    /// [`Environment::new`] and hands back the **same** pointer, which is
    /// exactly what [`concurrent_environment_creations`] pins. Ten live
    /// environments means ten equal pointers, not ten distinct ones. So no
    /// arrangement of this test can assert address inequality and be right; the
    /// assertion is deleted rather than repaired.
    ///
    /// # What it asserts instead
    ///
    /// The property the test's name promises, which *is* deterministic: each
    /// cycle tears the singleton down, and the next `build()` creates a new
    /// environment instead of quietly reusing the previous one. Three
    /// observations per iteration say so, and the third is the one with teeth:
    ///
    /// 1. before the build, the singleton is null and unreferenced -- the
    ///    previous iteration's `Drop` really released it, rather than leaking it
    ///    or leaving a dangling pointer behind;
    /// 2. after the build, it is non-null and referenced, and the `Environment`
    ///    handed back reads the same pointer the singleton holds;
    /// 3. the environment carries **this** iteration's name. Only the branch of
    ///    [`Environment::new`] that actually calls `CreateEnvWithCustomLogger`
    ///    records the name; the reuse branch leaves the previous name in place
    ///    and merely warns. A `build()` that reused iteration `i - 1`'s
    ///    environment would therefore report iteration `i - 1`'s name here --
    ///    which is the failure the deleted `assert_ne!` was reaching for, spelled
    ///    as something the code guarantees rather than something the allocator
    ///    happens to do.
    ///
    /// Still `#[ignore]`d, as it has been since upstream: it is a lifecycle
    /// probe over ten create/destroy cycles of a process-global object, and
    /// `env_is_initialized` already gates one cycle of the same property in the
    /// default suite. Run it with `cargo test -p onnxruntime --lib -- --ignored`.
    #[ignore = "lifecycle probe over ten process-global create/destroy cycles; run with --ignored"]
    #[test]
    fn sequential_environment_creation() {
        let _concurrent_run_lock_guard = super::test_lock();

        for i in 0..10 {
            let name = format!("sequential_environment_creation: {}", i);

            assert!(
                !G_ENV.is_initialized(),
                "iteration {i}: an Environment from the previous iteration is still referenced"
            );
            assert_eq!(
                G_ENV.env_ptr(),
                std::ptr::null_mut(),
                "iteration {i}: the previous iteration's Drop did not clear the singleton"
            );

            let env = Environment::builder()
                .with_name(name.clone())
                .with_log_level(LoggingLevel::Warning)
                .build()
                .unwrap();

            assert!(
                G_ENV.is_initialized(),
                "iteration {i}: building an Environment did not reference the singleton"
            );
            assert_ne!(
                G_ENV.env_ptr(),
                std::ptr::null_mut(),
                "iteration {i}: the singleton is still null after a successful build"
            );
            assert_eq!(
                env.env_ptr(),
                G_ENV.env_ptr(),
                "iteration {i}: the Environment handed back does not hold the singleton's pointer"
            );

            // The one that distinguishes "created" from "reused": the reuse
            // branch of `Environment::new` never writes the name.
            assert_eq!(
                env.name(),
                name,
                "iteration {i}: this build reused an earlier environment instead of creating one"
            );
        }

        assert!(
            !G_ENV.is_initialized(),
            "the last iteration left an Environment alive"
        );
        assert_eq!(
            G_ENV.env_ptr(),
            std::ptr::null_mut(),
            "the last iteration's Drop did not clear the singleton"
        );
    }

    #[test]
    fn concurrent_environment_creations() {
        let _concurrent_run_lock_guard = super::test_lock();

        let initial_name = String::from("concurrent_environment_creation");
        let main_env = Environment::new(initial_name.clone(), LoggingLevel::Warning).unwrap();
        let main_env_ptr = main_env.env_ptr() as usize;

        let children: Vec<_> = (0..10)
            .map(|t| {
                let initial_name_cloned = initial_name.clone();
                std::thread::spawn(move || {
                    let name = format!("concurrent_environment_creation: {}", t);
                    let env = Environment::builder()
                        .with_name(name)
                        .with_log_level(LoggingLevel::Warning)
                        .build()
                        .unwrap();

                    assert_eq!(env.name(), initial_name_cloned);
                    assert_eq!(env.env_ptr() as usize, main_env_ptr);
                })
            })
            .collect();

        assert_eq!(main_env.name(), initial_name);
        assert_eq!(main_env.env_ptr() as usize, main_env_ptr);

        let res: Vec<std::thread::Result<_>> =
            children.into_iter().map(|child| child.join()).collect();
        assert!(res.into_iter().all(|r| std::result::Result::is_ok(&r)));
    }
}
