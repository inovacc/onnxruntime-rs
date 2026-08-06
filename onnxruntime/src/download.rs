//! Module controlling models downloadable from ONNX Model Zoo
//!
//! Pre-trained models are available from the
//! [ONNX Model Zoo](https://github.com/onnx/models).
//!
//! A pre-trained model can be downloaded automatically using the
//! [`SessionBuilder`](../session/struct.SessionBuilder.html)'s
//! [`with_model_downloaded()`](../session/struct.SessionBuilder.html#method.with_model_downloaded) method.
//!
//! See [`AvailableOnnxModel`](enum.AvailableOnnxModel.html) for the different models available
//! to download.

#[cfg(feature = "model-fetching")]
use std::{
    fs, io,
    path::{Path, PathBuf},
    time::Duration,
};

#[cfg(feature = "model-fetching")]
use crate::error::{OrtDownloadError, Result};

#[cfg(feature = "model-fetching")]
use tracing::info;

pub mod language;
pub mod vision;

/// Available pre-trained models to download from [ONNX Model Zoo](https://github.com/onnx/models).
///
/// According to [ONNX Model Zoo](https://github.com/onnx/models)'s GitHub page:
///
/// > The ONNX Model Zoo is a collection of pre-trained, state-of-the-art models in the ONNX format
/// > contributed by community members like you.
#[derive(Debug, Clone)]
pub enum AvailableOnnxModel {
    /// Computer vision model
    Vision(vision::Vision),
    /// Natural language model
    Language(language::Language),
}

trait ModelUrl {
    fn fetch_url(&self) -> &'static str;
}

impl ModelUrl for AvailableOnnxModel {
    fn fetch_url(&self) -> &'static str {
        match self {
            AvailableOnnxModel::Vision(model) => model.fetch_url(),
            AvailableOnnxModel::Language(model) => model.fetch_url(),
        }
    }
}

/// Read and parse the `Content-Length` header out of a downloaded response.
///
/// `Content-Length` is not guaranteed: a server answering with chunked
/// transfer encoding is not required to send it, and a legal HTTP response
/// can omit or malform it. Extracted from [`AvailableOnnxModel::download_to`]
/// so the missing/unparseable-header path is unit-testable without a network
/// server (docs/BACKLOG.md BL-017).
#[cfg(feature = "model-fetching")]
fn parse_content_length(
    headers: &ureq::http::HeaderMap,
) -> std::result::Result<usize, OrtDownloadError> {
    headers
        .get(ureq::http::header::CONTENT_LENGTH)
        .and_then(|value| value.to_str().ok())
        .and_then(|s| s.parse::<usize>().ok())
        .ok_or(OrtDownloadError::ContentLengthError)
}

impl AvailableOnnxModel {
    #[cfg(feature = "model-fetching")]
    #[tracing::instrument]
    pub(crate) fn download_to<P>(&self, download_dir: P) -> Result<PathBuf>
    where
        P: AsRef<Path> + std::fmt::Debug,
    {
        let url = self.fetch_url();

        let model_filename = PathBuf::from(url.split('/').last().unwrap());
        let model_filepath = download_dir.as_ref().join(model_filename);

        if model_filepath.exists() {
            info!(
                model_filepath = format!("{}", model_filepath.display()).as_str(),
                "File already exists, not re-downloading.",
            );
            Ok(model_filepath)
        } else {
            info!(
                model_filepath = format!("{}", model_filepath.display()).as_str(),
                url = format!("{:?}", url).as_str(),
                "Downloading file, please wait....",
            );

            // ureq 3 moved every timeout onto the config builder: the request
            // builder's `.timeout(Duration)` from ureq 2 no longer exists, and
            // `timeout_global` is the one that bounds the whole call the way
            // the old single knob did.
            let resp = ureq::get(url)
                .config()
                .timeout_global(Some(Duration::from_secs(180))) // 3 minutes
                .build()
                .call()
                .map_err(Box::new)
                .map_err(OrtDownloadError::UreqError)?;

            // ureq 3 hands back an `http::Response<Body>`, so headers come from
            // the `http` crate's `HeaderMap` (case-insensitive lookup) rather
            // than from ureq's own `has`/`header` pair.
            //
            // ureq 2's `assert!(resp.has("Content-Length"))` followed by
            // `.unwrap()` panicked on a missing or unparseable header; the
            // ureq 3 port initially kept that failure shape with `.expect()`
            // (docs/BACKLOG.md BL-017). A server answering with chunked
            // transfer encoding is not required to send `Content-Length` at
            // all, so a missing header is network-shaped input the server
            // controls, not a programming error -- it is reported through
            // `OrtDownloadError::ContentLengthError` instead of panicking.
            let len = parse_content_length(resp.headers())?;
            info!(len, "Downloading {} bytes...", len);

            // The body is a separate value in ureq 3; taking it by value gives
            // a reader that owns the connection, which is what `io::copy` needs
            // below.
            let mut reader = resp.into_body().into_reader();

            let f = fs::File::create(&model_filepath).unwrap();
            let mut writer = io::BufWriter::new(f);

            let bytes_io_count =
                io::copy(&mut reader, &mut writer).map_err(OrtDownloadError::IoError)?;

            if bytes_io_count == len as u64 {
                Ok(model_filepath)
            } else {
                Err(OrtDownloadError::CopyError {
                    expected: len as u64,
                    io: bytes_io_count,
                }
                .into())
            }
        }
    }
}

#[cfg(all(test, feature = "model-fetching"))]
mod tests {
    use super::*;

    // BL-017 falsification: a fake `HeaderMap` stands in for the network
    // response so the missing/unparseable-header path is exercised without a
    // server. Before the fix, the equivalent inline code
    // (`.expect("the model-zoo response must carry a parseable
    // Content-Length")`) panicked on exactly this input instead of returning
    // this error.

    #[test]
    fn a_response_with_no_content_length_header_is_an_error_not_a_panic() {
        let headers = ureq::http::HeaderMap::new();

        let result = parse_content_length(&headers);

        assert!(matches!(result, Err(OrtDownloadError::ContentLengthError)));
    }

    #[test]
    fn a_content_length_header_that_does_not_parse_as_a_number_is_an_error_not_a_panic() {
        let mut headers = ureq::http::HeaderMap::new();
        headers.insert(
            ureq::http::header::CONTENT_LENGTH,
            ureq::http::HeaderValue::from_static("not-a-number"),
        );

        let result = parse_content_length(&headers);

        assert!(matches!(result, Err(OrtDownloadError::ContentLengthError)));
    }

    #[test]
    fn a_negative_content_length_header_is_an_error_not_a_panic() {
        // usize::parse rejects a leading '-'; this is the "unparseable" case
        // arriving via a value that looks numeric at a glance.
        let mut headers = ureq::http::HeaderMap::new();
        headers.insert(
            ureq::http::header::CONTENT_LENGTH,
            ureq::http::HeaderValue::from_static("-1"),
        );

        let result = parse_content_length(&headers);

        assert!(matches!(result, Err(OrtDownloadError::ContentLengthError)));
    }

    #[test]
    fn a_well_formed_content_length_header_parses_to_its_value() {
        let mut headers = ureq::http::HeaderMap::new();
        headers.insert(
            ureq::http::header::CONTENT_LENGTH,
            ureq::http::HeaderValue::from_static("12345"),
        );

        assert_eq!(parse_content_length(&headers).unwrap(), 12345);
    }
}
