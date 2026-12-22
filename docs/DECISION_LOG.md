# Architectural Decision Log — PrismGraph

## ADR-001 · Vertical Slice First (End-to-End Search + Visual Metadata Pipeline)
- **Context:** Blocking storefront search until 100% of a catalog finishes VLM enrichment delays deployment and makes partial-enrichment failure modes invisible.
- **Decision:** Build around a clean 5-surface API/UI contract (`Storefront`, `Architecture`, `Proof`, `Trace`, `Staff`), run deterministic masked OpenCV pixel analysis immediately, and execute blind VLM enrichment progressively while surfacing live `verified_coverage` metrics.

## ADR-002 · Masked OpenCV + Blind VLM Dual-Reader (Four Vision Safeguards)
- **Context:** Real catalog audits show flattened color tags (e.g., `"Rose Gold"` stored as `"Gold"`), mixed front/temple materials (`TR90` front + `Stainless Steel` temples), and rimless frames with fragile contours.
- **Decision:**
  1. Mask white studio backgrounds, lens interiors, and specular glare before computing CIELAB `L*/C*` pastel values.
  2. Split `front_transparency` and `temple_transparency` into separate visual attributes.
  3. Preserve aspect ratio on rim contours and emit `contour_confidence` (routing low-confidence rimless/tilted frames to human review instead of guessing).
  4. Never pass `product_name` into the VLM tagger (`temperature=0`); cross-check against catalog text afterward so dual-reader agreement stays unbiased.

## ADR-003 · Honest Dirty-Data Handling & RAM-Only Photo Privacy
- **Context:** Production catalogs frequently omit physical millimeter fields (`bridge_mm`, `lens_width_mm`, `frame_size`), and user-uploaded reference photos contain sensitive biometric PII.
- **Decision:** Never fabricate missing millimeter dimensions (`needs_store_check=true`). Process uploaded/webcam/base64 photos strictly in RAM buffers and discard immediately with zero disk or object-storage writes (enforced by `tests/test_privacy.py`).

## ADR-004 · Two-Layer Isolated Pre-Commit Guard (Including Untrusted Image Text)
- **Context:** Prompt-only safety fails under adversarial inputs, and a guard seeing only user text can miss prompt instructions embedded inside uploaded images.
- **Decision:** Enforce a strict post-plan, pre-write guard. Layer 1 applies deterministic policy, action-permission checks, caller `Idempotency-Key` deduplication, and `expected_revision` optimistic locking (`409 Conflict`). Layer 2 runs an isolated guard model that never sees agent reasoning, wraps image-extracted text as `<UNTRUSTED_DATA>`, and fails closed on error or timeout.

## ADR-005 · Zero-CDN Self-Contained Operator & Storefront UI
- **Context:** External CDN dependencies create fragile offline/VPC deployments and supply-chain exposure for internal operator consoles.
- **Decision:** Ship zero-dependency static HTML/CSS/JS surfaces (`index.html`, `architecture.html`, `proof.html`, `trace.html`, `staff.html`) with shared design tokens (`static/css/tokens.css`), XSS-safe `textContent` rendering, and direct FastAPI static serving.

## ADR-006 · Three Production Edge-Case Bugs Locked Into Permanent Regressions
Adversarial probing surfaced three real failure modes that are permanently locked into `tests/test_regressions.py`:
1. **Mixed-Material Leakage:** `"black front frame with transparent temples"` erroneously added `must: front_transparency` because `"transparent"` matched `"transparent temples"`. **Fix:** Parse and strip temple-transparency phrases before evaluating front transparency; enforce `temple_transparency` independently in `check_must_haves`.
2. **Off-Domain Silent Fallback:** `"recommend a wireless bluetooth speaker under 2000"` returned 10 eyeglasses under ₹2000. **Fix:** Detect off-domain queries without eyewear signals and return honest `status="ask"` (`Outside Eyewear Domain`) with 0 results.
3. **Upper/Lower Rim Directionality Ignored:** `"keep top rim structured, soften the bottom rim"` produced 0 preference chips. **Fix:** Added `target_upper_rim` and `target_lower_rim` extraction & visual scoring.
