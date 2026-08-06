//! The named result set produced by one inference run.
//!
//! [`Session::run`](crate::session::Session::run) returns an [`Outputs`] rather
//! than a `Vec`, for one reason: **the names belong to the model, not to the
//! caller.** ONNX output names are part of the graph, and a model with two
//! outputs whose order happens to change between exports would silently swap
//! them under a positional API. Here the name the model declares is carried
//! alongside the value it produced, so [`get`](Outputs::get) can be wrong out
//! loud instead of right by coincidence.
//!
//! Positional access is still available -- `outputs[0]` -- because a
//! single-output model is the common case and naming it adds nothing.

use std::ops::Index;

use crate::{
    Value,
    error::{OrtError, Result},
};

/// The values one inference run produced.
///
/// In the model's own output order, keyed by the model's own output names.
/// Every [`Value`] here owns its `OrtValue`, so dropping the `Outputs` releases
/// all of them.
///
/// # What "the values one run produced" means for a pre-allocated run
///
/// [`Session::run`](crate::session::Session::run) fills this with every output
/// the model declares. [`Session::run_into`](crate::session::Session::run_into)
/// fills it with the outputs **the runtime allocated** — i.e. the ones the
/// caller did not supply a buffer for — still in model order and still under the
/// model's own names.
///
/// That is not a weakening of the invariant above but the thing that preserves
/// it: an output the caller pre-allocated is already owned by the caller's own
/// [`Value`], and putting it here as well would mean two owners for one
/// `OrtValue`. What this type guarantees is that every `Value` in it owns what
/// it holds; a set that is empty because the caller pre-allocated everything
/// still satisfies that.
///
/// # Example
///
/// ```no_run
/// # use std::error::Error;
/// # use onnxruntime::{environment::Environment, ndarray::Array, Value};
/// # fn main() -> Result<(), Box<dyn Error>> {
/// # let environment = Environment::builder().with_name("example").build()?;
/// # let session = environment.new_session_builder()?.with_model_from_file("model.onnx")?;
/// # let array = Array::linspace(0.0_f32, 1.0, 100);
/// # let input = Value::from_array(array.view().into_dyn())?;
/// let outputs = session.run([(session.inputs[0].name.as_str(), &input)])?;
///
/// // By name -- the model's name, checked:
/// let by_name = outputs.get(&session.outputs[0].name)?.try_view::<f32>()?;
/// // ...or by position:
/// let by_index = outputs[0].try_view::<f32>()?;
/// assert_eq!(by_name.shape(), by_index.shape());
/// # Ok(())
/// # }
/// ```
#[derive(Debug)]
pub struct Outputs {
    /// Parallel to `values`, and the same length. Held as a separate `Vec`
    /// rather than as `Vec<(String, Value)>` so that `names()` can hand out
    /// `&str`s without walking pairs.
    names: Vec<String>,
    values: Vec<Value>,
}

impl Outputs {
    /// Pairs the model's output names with the values the run produced.
    ///
    /// Private: only `Session::run` can build one, and only from names it read
    /// out of the session. A public constructor would let a caller relabel a
    /// tensor, which is exactly what this type exists to prevent.
    pub(crate) fn new(names: Vec<String>, values: Vec<Value>) -> Self {
        debug_assert_eq!(
            names.len(),
            values.len(),
            "an output name and its value are produced together"
        );
        Outputs { names, values }
    }

    /// How many values this run produced.
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// Whether this run produced no values at all.
    ///
    /// A model with no outputs is rejected at session creation, so in practice
    /// this is always `false`; it exists because `len` without `is_empty` is a
    /// lint, and because "always false" is a property of the *model loader*, not
    /// of this type.
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// The model's output names, in order.
    pub fn names(&self) -> impl Iterator<Item = &str> + '_ {
        self.names.iter().map(String::as_str)
    }

    /// The value the model produced for the output called `name`.
    ///
    /// # Errors
    ///
    /// [`OrtError::UnknownOutputName`] if the model has no such output. The
    /// error carries the names it *does* have, because the overwhelmingly likely
    /// cause is a typo or a stale assumption about the graph.
    pub fn get(&self, name: &str) -> Result<&Value> {
        match self.names.iter().position(|n| n == name) {
            Some(i) => Ok(&self.values[i]),
            None => Err(OrtError::UnknownOutputName {
                name: name.to_owned(),
                available: self.names.clone(),
            }),
        }
    }

    /// Iterates over `(name, value)` pairs in the model's output order.
    pub fn iter(&self) -> impl Iterator<Item = (&str, &Value)> + '_ {
        self.names
            .iter()
            .map(String::as_str)
            .zip(self.values.iter())
    }
}

/// Positional access.
///
/// Panics on an out-of-range index, like every other `Index` impl in Rust. Use
/// [`Outputs::get`] when the output is identified by name, which is the form
/// that reports a miss rather than panicking.
impl Index<usize> for Outputs {
    type Output = Value;

    fn index(&self, index: usize) -> &Value {
        &self.values[index]
    }
}

impl<'a> IntoIterator for &'a Outputs {
    type Item = (&'a str, &'a Value);
    type IntoIter = std::iter::Zip<
        std::iter::Map<std::slice::Iter<'a, String>, fn(&'a String) -> &'a str>,
        std::slice::Iter<'a, Value>,
    >;

    fn into_iter(self) -> Self::IntoIter {
        let as_str: fn(&'a String) -> &'a str = String::as_str;
        self.names.iter().map(as_str).zip(self.values.iter())
    }
}

impl IntoIterator for Outputs {
    type Item = (String, Value);
    type IntoIter = std::iter::Zip<std::vec::IntoIter<String>, std::vec::IntoIter<Value>>;

    /// Consumes the set, handing over ownership of each `OrtValue`.
    fn into_iter(self) -> Self::IntoIter {
        self.names.into_iter().zip(self.values)
    }
}
