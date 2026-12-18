# Identification by photo (prepared, switched off)

Status: the architecture and interfaces are in place. **Recognition is off** (`ENABLE_IMAGE_RECOGNITION=false`,
`ENABLE_OCR=false`). No picture is analysed and no model is called for pictures.

## Pieces

- `app/domain/images.py`:
  - `ImageInput`: bytes, type, side, and the customer's consent. Never stored.
  - `ImageAnalyzer` protocol: `analyze(image) -> ImageAnalysisResult`.
  - `ImageAnalysisResult`: `Reading`s, i.e. text, script, language, field (value, issuer, year, signature, serial,
    catalog number) and a confidence.
  - `OcrEngine` protocol. `DisabledImageAnalyzer` raises `ImageUnavailable`. `analyzer_for(settings)` picks the
    analyzer.
- `app/domain/observations.py`:
  - `Observation`: one fact and where it came from (customer text, photo OCR, photo model), with a confidence.
  - `merge`: keeps the customer's statement over a photo reading, and keeps **conflicts** visible (e.g. the photo
    reads 1923, the customer said 1922) so the dialogue can ask.
  - `from_image`: turns readings into observations.
- Tool `analyze_photo` is registered but reports "unavailable", so it shows on the settings page.
- Route `POST /api/chat/<id>/photo` (`ChatService.submit_photo`) answers 503 "not available yet". The page does
  not offer an upload.

## Turning it on later

1. Implement an `ImageAnalyzer`, for example a vision model through the `ModelPool` with the "vision" capability,
   or a local OCR engine for the text.
2. Set the flags. `analyzer_for` returns the real analyzer.
3. Photo observations go through `merge` into `SearchCriteria.observations`. The rest of the graph (place finder,
   ranking, search step) works unchanged on observations.
4. Before enabling, define:
   - the budget per photo (`image_downloads`, model calls);
   - consent text;
   - "no storage" (bytes stay in memory for the turn only).

Pictures that are shown today are Wikimedia Commons illustrations. After the list is published, the page asks for
them (`POST /api/chat/<id>/pictures`). They are compared in memory with the catalog's pictures: a picture that
looks different is rejected, and an unverified one never replaces a catalog picture.
