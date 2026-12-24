# GridTalk implementation plan

Vision: "Talk to your spreadsheet without data ever leaving your PC." A
lightweight, local-first evolution of ExcelGRAG, built on Gridcraft.

## Privacy model

No redaction layer in GridTalk. Local backend = nothing leaves the PC.
External OpenAI-compatible backend = passage (with cell values) sent
verbatim. A redacting proxy is a separate future project; GridTalk
supports it unchanged by pointing `base_url` at the proxy.

## Phase 1: Architecture & scaffolding — DONE (scaffold)

- [x] Public repo `sjvrensburg/GridTalk`
- [x] Gridcraft vendored as submodule at `vendor/gridcraft`, pinned in `UPSTREAM.md`
- [x] Workspace crates: `gridtalk-adapter`, `gridtalk-graph`, `gridtalk-index`, `gridtalk-infer`, `gridtalk-agent` (added 2026-11-13), `gridtalk-app`, `gridtalk-ui`
- [x] Decision records 0001 (fork-vs-embed), 0002 (no-redaction)
- [x] Settings skeleton (`gridtalk-infer::config`, `config.example.toml`)
- [x] CI: fmt, clippy, test
- [ ] Rebase cadence: monthly upstream sync (half-day budget); last synced 2026-12-24 (see "Gridcraft sync" at the end)

## Phase 2: Data ingestion & grid UI — IN PROGRESS

- [x] Snapshot interchange type (`WorkbookSnapshot` / `SheetSnapshot`)
- [x] CSV/TSV ingestion incl. quoted fields, type inference, formulas
- [x] Typed `UnsupportedFormat` errors for unsupported formats (explicit, not silent); XLSB/XLS/XLSM were refused here until they were accepted (below)
- [x] XLSX/ODS via Gridcraft `xlsx` crate (`load_gridcraft_bytes`, XLSX round-trip + ODS fixture tests). Known limits: ODS is data-only (Gridcraft imports formula results as constants, so what-if on `.ods` changes nothing; the reader's warning says so), and XLSX save writes the source Gridcraft workbook with the edits overlaid, so it keeps what Gridcraft read (decision 0005)
- [x] Incremental dirty-range re-snapshot (`IncrementalSnapshot`: 500 ms debounce, dirty-range list, revision counter). The UI consumes the dirty ranges since Phase 1b and Phase 2 of the review follow-ups below (incremental index and graph); an edit that cannot be applied is reported in the UI status
- [x] egui grid+chat shell (`gridtalk-ui`: editable grid, chat pane, settings window) — on egui/eframe directly; Gridcraft `ui-egui` ribbon reuse remains a later swap

## Phase 3: Graph-RAG & inference — IN PROGRESS

- [x] Region/header detection, lifted graph (workbook→sheet→region→column)
- [x] Lifted-edge invariant check re-derived from raw formulas
- [x] Lexical TF-IDF index with cited passages (tantivy swap keeps this API)
- [x] `ChatBackend` trait: streaming + cancellation
- [x] OpenAI-compatible external backend (verbatim send over http or certificate-verified https via rustls; extra CAs from `GRIDTALK_CA_FILE`)
- [x] Deterministic echo backend for tests/demos
- [x] Inference: single llama.cpp-over-Vulkan engine (decision 0004); `gridtalk spike <model.gguf>` validates a GGUF header (header-only, not a load test)
- [x] Local embeddings + hybrid fusion: offline n-gram `EmbeddingModel` (bge-small ONNX remains an adapter swap behind the same trait), cosine vector index, Reciprocal Rank Fusion of lexical+vector rankings (`HybridIndex`, used by UI chat, investigate, MCP and CLI `ask`)
- [x] Model management: `~/.cache/gridtalk/models` (or `GRIDTALK_MODEL_CACHE`), GGUF metadata parser, `gridtalk models import|download|remove|list`, http/https download following up to 5 redirects (absolute or relative; never https→http), chunked or Content-Length bodies with truncation detected either way
- [x] Investigate tool-loop harness (Phase 3b): `gridtalk investigate` — search → expand → get_cells → list_formulas → what_if tools with a recorded trail and citations; formula evaluation and what-if recomputation through Gridcraft's calc engine (`gridcraft-calc`: its full function library incl. VLOOKUP/INDEX/MATCH/PV/SUMPRODUCT, defined names, 3D references, Excel rounding), so a what-if change flows through lookup tables instead of stopping at cached values; unparseable formulas are typed parse errors, and so are the cells that depend on them. Gridcraft is the only evaluator
- [x] Bounded search passages: regions are indexed whole, but a hit returns at most 4,000 characters — header plus the rows matching the query, labelled with their sheet rows, flagged `truncated`, with a note counting rows shown, matching and total and naming a bounded range to read next

## Phase 4: Dual-view & polish — IN PROGRESS

- [x] `ViewState` two-way sync state machine (node→range, cell→node) with tests
- [x] Terminal dual-view rendering (`gridtalk view`)
- [x] egui graph pane: force layout computed in a worker thread, cached per revision, click-to-select nodes; formula results evaluated on a worker thread (previous result shown until the new one lands); chat in a resizable panel (a right-hand column since 2026-11-11)
- [x] Split / Graph-full / Grid-full modes persisted per workbook (platform config dir: `~/.config/gridtalk/ui-state.json` on Linux, `%APPDATA%\gridtalk\ui-state.json` on Windows)
- [x] Settings window (config path, verbatim-send notice, llama.cpp GPU layers and context limit)
- [x] First-run wizard (privacy posture → backend/model → ready; writes `config.toml`, persisted `first_run_done`)
- [x] Installers: tag-triggered release workflow (Linux/Windows archives attached to the GitHub Release; macOS is not a target, decision 0004) + `scripts/install.sh`; release workflow is exercised on the first `v*` tag

- [x] Real-model generation: llama.cpp over Vulkan generates from real GGUFs incl. Qwen3-MoE (see Single-engine pivot below)
- [x] Gridcraft ribbon reuse: companion-app composition (`gridtalk open-in-gridcraft`), decision 0003 — embedding rejected (forked egui + `SheetApp` ownership)

## Validation

`cargo test --workspace`, `cargo clippy --workspace --all-targets`,
`cargo fmt --check` on every push. Synthetic fixtures only — never
commit a real spreadsheet.

## Code review (multi-agent, adversarially interrogated)

A 6-reviewer / 6-skeptic workflow produced 130 surviving findings
(7 refuted, including the standard-IDF and provably-safe unwrap
claims). All high and medium findings, and the low findings with
code-level fixes, were addressed in the review-fix commit:
formula-ref range expansion and literal skipping, cross-sheet
lifting, stream CSV parsing, evaluator `$` refs / trailing tokens
/ aggregate semantics / depth and area caps, HTTP status +
chunked + timeouts + key-over-cleartext refusal, GGUF depth and
overflow guards, header-only model I/O with atomic renames, EOS
by token id with incremental BPE decode, hybrid `vector_only`
flagging, async (worker-thread) chat in the UI, formula-preserving
cell editing with save-to-disk, sheet tabs, virtualised rows, a
real file dialog, and CI/release hardening (least-privilege
permissions, `--locked`, CI jobs for all crates, create-once releases
with a version gate). Remaining known limits: the release
workflow is first exercised on a `v*` tag, and Windows Vulkan
runtime behaviour is verified only by inspection (no Windows test
hardware).

## Single-engine pivot (feat/llama-cpp-vulkan, decision 0004)

- [x] Local inference is llama.cpp over Vulkan only; candle and
  mistral.rs backends and the engine ladder are removed
- [x] Qwen3-30B-A3B MoE generates locally (~9.7 tok/s incl. load)
- [x] Platforms: Linux + Windows; macOS dropped from CI/release
- [x] llama.cpp GPU-layer/context settings exposed in the UI (Settings window; `n_gpu_layers` / `n_ctx` in `[inference]`)

## Codebase review follow-ups (2026-11-09)

From `docs/codebase-review.md`, after verifying its claims (see its
"Verification" section). Ordered by priority.

Phase 0 — silent data loss and wrong numbers:

- [x] Edits anywhere in Excel's grid are applied unless they would push the workbook past `MAX_SNAPSHOT_CELLS`; dropped edits and their reason are shown in the UI status; the UI drains dirty ranges after each rebuild
- [x] A formula Gridcraft cannot parse gets a `#NAME?` value before recalculation, so its dependents fail instead of using its cached value; first direct `calc.rs` tests
- [x] One capped reader (`read_workbook_bytes`: regular files only, at most cap + 1 bytes) for `load_path`, MCP `load` and `hash_of`
- [x] Gridcraft `ReadReport` warnings kept in `WorkbookSnapshot::warnings` and surfaced in `open_workbook`, CLI stderr and the UI status (incl. ODS "data-only import")
- [x] UI asks once per opened .xlsx/.ods workbook before an .xlsx save drops formatting, merges, charts and tables (until the next item lands); the save buttons say so on hover

Phase 1 — structural:

- [x] Keep the original Gridcraft workbook alongside the snapshot (decision 0005): `WorkbookSnapshot::source`; `to_gridcraft_workbook` overlays only changed cells (keeping their style), so styles, merges, tables/structured refs, array formulas, the date system and error cells survive save and eval. The UI's "XLSX save loses formatting" prompt is gone. Editing a table header renames the column and its structured references. Known limit: a snapshot whose sheets were renamed, added or removed falls back to snapshot-only conversion
- [x] One cached calc engine per workbook revision (`eval::EvalCache`/`Evaluator`) for MCP sessions, `Tools` (investigate, `tools call`), bench task generation and the UI eval worker; what-if runs on a clone, recalculating only the override's dependents. Measured on 5,000 `SUM(A:A)` rows: the first evaluation still costs the full recalculation (~0.9 s), the next 100 cell reads take 17 µs together. A what-if whose override every row depends on still recalculates every row (Gridcraft's cost)
- [x] UI keeps the selection after an edit, and the graph layout when the edit leaves the graph's nodes and edges unchanged. Each rebuild hands its worker a copy of the snapshot that shares every row (the formula worker shares that copy)
- The incremental-rebuild item was split on 2026-11-10 after measuring (release build, one cell edited; test workbooks of 30k, 300k and 1.2M cells across 1–4 sheets). Before Phase 1b, each edit cost 29 ms, 0.58 s and 2.7 s, all on the UI thread, so a large workbook froze for seconds per edit. `check_invariants` was ~60% of `build_graph`, and the index update cost as much as a full index build

Phase 1b — edit latency (independent of the lineage rules):

- [x] Rebuild the graph and index on a worker thread after an edit (`RebuildJob`): the UI never blocks; chat and Save wait for a rebuild in flight; the rebuild's snapshot copy is shared with the formula worker
- [x] Cheaper graph build and invariant check: `NodeLocator` groups region/column nodes by sheet, so a cell lookup is an integer scan of one sheet's nodes instead of a case-folded name comparison against every node. `build_graph` per edit: 17→4.6 ms, 413→54 ms, 1.73→0.33 s
- [x] Incremental index from dirty ranges (`HybridIndex::update_dirty`): a region that kept its range and that no edit touched keeps its lexical document and vectors without being re-rendered. Index update per edit: 162→43 ms (300k cells), 0.96→0.29 s (1.2M). Total per edit, now off the UI thread: 18 ms, 97 ms, 0.63 s
- [x] No full snapshot copy on the UI thread per edit: `SheetSnapshot::cells` rows are `Arc`-shared (`Row`), so copying a snapshot for the rebuild and formula workers copies one pointer per row, and an edit copies only its row (`SheetSnapshot::cell_mut`). Snapshot copy at 1.2M cells: 33 ms → 1.5 ms (300k: 5.9 → 0.46 ms); a flush that has to copy a row still held by a worker takes ~1 ms

Phase 2 — agent-facing correctness:

- [x] `get_cells` returns the evaluated value plus the typed cached value (formula cells carry `result`, `cached_result` and `error`; one calc batch per call); cell parsing rejects refs outside the sheet grid, and the error says so
- [x] CLI `ask` uses `HybridIndex` (vector-only hits are marked); investigate's what-if discovery finds text and boolean dependents, from one override copy (`Evaluator::with_override`) instead of a copy per candidate
- [x] Graph lineage from Gridcraft's dependency analysis (`lineage.rs`, `gridcraft_calc::eval::precedents`): 3D refs (`Jan:Mar!A2` reads A2 on each sheet in the span; it was misread as columns JAN:MAR), defined names (resolved through their formulas, sheet scope first, nested names to depth 8), range-end sheet qualifiers checked (`Sheet2!A1:Sheet1!B2`, which Gridcraft rejects, keeps its two cells instead of inventing a `Sheet2!A1:B2` rectangle), and running totals (a column reading itself keeps its self-edge). Areas map to the column nodes they touch, exactly rather than by sampling large ranges; the invariant check maps the same areas by an independent coverage rule. A formula Gridcraft cannot parse falls back to the lexical extractor. Structured references still lift no edges (Gridcraft flags them dynamic). Cost: `build_graph` per edit 4.6→6.3 ms, 54→72 ms, 0.33→0.43 s (30k/300k/1.2M cells)
- [x] Incremental graph rebuild from dirty ranges (`GraphCache`, `build_graph_cached`; the UI's rebuild job carries the cache like the index): only formulas inside the edited ranges are re-parsed and only the sheets they touch re-detect their regions; the cache resets when the sheets or defined names change. Lifting and the invariant check still run over the whole graph from the cached areas, so edges into a sheet whose regions shifted stay right (a test compares cached and fresh builds after each of a sequence of edits). Each cached rebuild also re-parses a rotating window of 256 reused entries from the cells' current text (`CACHE_AUDIT_SAMPLE`); a mismatch, which would mean the edit tracking missed a change, drops the cache and rebuilds from scratch with a warning on stderr, so the invariant check's shared areas cannot hide a stale cache for long. `build_graph` per edit: 6.3→2.8 ms, 72→38 ms, 0.43→0.20 s (30k/300k/1.2M cells). Not done: an edited region is still re-indexed whole, which dominates the remaining 0.29 s at 1.2M cells
- [x] `workbook_info` tool (sheets, defined names, regions, load warnings, limits); MCP annotations (`readOnlyHint`, `destructiveHint: false`) on every tool; A1 examples, the quoting rule and limits in tool descriptions. MCP's tool list is now derived from `ToolRequest::schemas()`, so a tool is defined once
- [x] One typed error envelope (`ErrorKind`): tool failures are `isError` results with `{"error": {"kind", "message"}}`, protocol errors carry `data.kind`; `expand` capped at 200 edges with `total_edges`/`truncated`; search reports `limit`/`limit_clamped`; re-opening a path (canonicalised) reuses its session. MCP builds each request through `ToolRequest`'s serde
- [x] Reader warnings reach the agent after a silent reload: when `fresh()` reloads a changed file, its new `warnings` are reported on the next tool response, not only by `open_workbook` (`reloaded: {"warnings": [...]}`)
- [x] Invariant check's coverage rule without the quadratic scan: `AreaNodes` indexes each sheet's nodes by the columns they span, so `nodes_by_coverage` tests a column against the few nodes on it instead of every node on the sheet (a test checks it gives the old scan's answer for every small area over three layouts). A 250-column region with 2,000 row-total formulas: `build_graph` 175 → 16 ms
- [x] Bench what-if tasks from Gridcraft lineage and typed values: `bench.rs` tries precedents from `lineage::Lineage` (names and 3D refs included, clipped to the cells a sheet has), and any typed change (`Value::differs_from`) makes a task. Text and boolean results become tasks with `expected_text`, judged by `judge_text` (the last value stated, as `judge_number` wants the final number: only citations may follow its last whole-word occurrence) in GridTalk and by the mirrored `_text_present` in `scripts/hermit`; numeric questions keep their wording, so their splits do not move. No bench scores are committed, so there is no baseline to redo in the repo; re-run any local CARDs, since the task set changed

Phase 3 — hardening (done 2026-11-10):

- [x] MCP `--root <dir>` allowlist (canonicalised, rechecked on reload; a missing file outside the roots reads as not allowed); `open_workbook` and tool calls run on worker threads (at most 4) with a `--timeout` (default 120 s) answered as a `timeout` error; a `--memory-budget` (default 4 GiB) next to `MAX_WORKBOOKS`, estimated as 16 × `WorkbookSnapshot::approx_bytes` (measured 12–25× on 5k–1.2M-cell workbooks). A timed-out call cannot be interrupted: it holds its slot until Gridcraft returns. Workbooks load one at a time and the budget is charged once a load finishes, so the peak can exceed it by one workbook being built; a reload that alone exceeds the budget closes its session with `over_budget`
- [x] Unpacked-size pre-scan of XLSX/ODS packages before Gridcraft parses them: the zip directory may declare at most 512 MiB. It reads only the directory, so a package that understates its sizes still passes; Gridcraft's reader then counts what it really unpacks (512 MiB per part, 1 GiB in all)
- [x] `create_new` temp files (adapter files and version directories, UI prefs, config and saves); 64 GiB model import cap, also for a source that grows while copied; cleartext-`http` warning to remote hosts even without an API key (CLI, every UI chat answer, Settings and the first-run wizard); GGUF header checked while a download streams in (the magic and version on the first 8 bytes, the full header from 64 KiB, at each doubling)

Phase 4 — tests and CI (done 2026-11-11):

- [x] Subprocess MCP stdio test (`crates/gridtalk-app/tests/mcp_stdio.rs`): runs the `gridtalk` binary to check calls refused before `initialize`, the handshake, a notification getting no reply, `tools/list`, an open/`get_cells`/reopen/close session under `--root`, tool errors (`unknown_workbook`, `path_not_allowed`) versus protocol errors (`unknown_tool`, a bad argument, an unknown method, a frame that is not JSON), a final request without a newline, exit 0 at end of input with nothing extra on stdout, and exit 1 (2 since the CLI item below) with a `gridtalk:` message and no frames for bad flags
- [x] Synthetic `.xlsx` files generated in tests with Gridcraft's writer (`crates/gridtalk-graph/tests/limits.rs`): values and formulas round-trip; the 4M-cell cap at and one row past the boundary, at Excel's last cell, and summed across sheets; the 32 MiB and 256 MiB file caps at and one byte past the cap (CSV, TSV, XLSX, ODS); empty workbooks (one or several empty sheets, an empty CSV, an empty sheet next to a filled one) load, build an empty graph and save
- [x] CI runs `pytest scripts/hermit` (a `conftest.py` stands in for `hermit-harness`, so only a pinned pytest is installed), and the MSRV job runs `cargo test --workspace` on 1.95 instead of `cargo check`

Phase 5 — features and UX:

- [x] Accept `.xlsm`, `.xltx`, `.xltm`, `.xls` and `.xlsb` (2026-11-11): the Gridcraft reader is chosen from the content (`sniff`), so a mislabelled file opens with a warning and an encrypted one gets a clear "password-protected" error; `.xls` keeps formulas, shared and array ones included; `.xlsm`/`.xltm` macros are kept, never run, and saved only to `.xlsm`/`.xltm` (`to_package_bytes` writes the kind the extension names; the UI says when an `.xlsx` save leaves macros out); `.xls`/`.xlsb` are read-only like `.ods`. Tests build every format in code (`crates/gridtalk-graph/tests/formats.rs`)
- [x] `.xlsb` formulas (2026-12-24, with the Gridcraft sync at the end): Gridcraft's XLSB reader was data-only, and upstream has since added the formula (Rgce) decoder this item asked for, so `.xlsb` now opens with its formulas and GridTalk's values-only warning is gone for it. calamine 0.38 had been reviewed and rejected: it drops shared and array formulas, table references and newer functions
- [ ] Opening password-protected workbooks (`gridcraft_xlsx::decrypt` takes the password); for now they are refused with a clear error
- [x] CLI (2026-11-11, `crates/gridtalk-app/src/cli.rs`): one command table drives `gridtalk help`, `gridtalk help <cmd>` and `gridtalk <cmd> [<sub>] --help`; `--version`/`-V`; exit codes 0 ok, 1 runtime, 2 usage, 3 input could not be read, 4 inference backend, 5 tool call reported an error; a strict parser for every command (unknown, duplicate or valueless flags, a flag in a positional slot, extra or missing arguments are usage errors naming the problem; `bench generate` and `bench run` take only their own flags); streamed tokens flushed one by one, and a closed stdout (`| head`) stops generation instead of panicking; `optimize` is an alias. `tests/cli.rs` runs the binary for each code. Not done: other output still panics on a closed stdout, and `ask` with no matching region exits 0
- [x] CLI follow-up (2026-11-11): `cli::parse_with` takes repeated flags (`mcp --root`), switches (`--allow-write`) and free text after the positionals (flags before the question, flag-shaped words inside it are text), so `ask`, `generate`, `investigate` and `mcp` use the one parser; flags may now come before the file. `optimise_round` returns `OptimiseError::{Scoring, Commit}`, so a backend failure while scoring exits 4 and a failed version commit exits 1
- [x] UI (2026-11-11): Ctrl+S save, Ctrl+O open, Ctrl+F a find bar (cell text and formula text across sheets, next/previous, jumps to and selects the match; Escape closes it); undo and redo of grid edits (Ctrl+Z, Ctrl+Y or Ctrl+Shift+Z; keystrokes in one cell editor are one change; `history.rs`, with `IncrementalSnapshot::current_value` giving the value an edit replaces, pending edits included; acting unless a text field is being typed in, so a cell editor keeps egui's own text undo while a grid cell only clicked into still undoes grid edits); a Settings "Inference backend" section (local `.gguf` path, or an OpenAI-compatible base URL, model name and API key variable, checked by the wizard's validation and written to the config in use); each chat answer's context ranges as a clickable "Sources:" line; a note at the top of the chat when older messages were removed. Tested through `handle_shortcuts` with synthetic key events. Not done: undo covers grid edits only (not sheet or workbook operations), the find bar searches the snapshot as of the last applied edit, it matches a formula's saved result but not one GridTalk computed (a CSV formula, or one just typed), it scans on the UI thread (a few-match query on a very large CSV can stall a frame)
- [x] UI layout and scaling (2026-11-11): chat is a full-height, resizable column on the right in every view (the Graph view had none), with a three-line input (Enter asks, Shift+Enter adds a line, Ctrl+L focuses it), messages under who sent them, a hint while the chat is empty, and Clear; Split view puts the graph under the grid; the find bar sits above both panes, so Ctrl+F works in the Graph view too; the toolbar wraps and the status moved to a bar at the bottom. The whole UI scales (egui zoom: Ctrl+= / Ctrl+- / Ctrl+0 and a −/%/+ control in the toolbar), starting at 125% and saved in `ui-state.json`. Not done: zoom does not follow a monitor change, and no test covers the layout itself (only the keys and the saved zoom)

Dependencies:

- [x] zip 3 advisories RUSTSEC-2026-0367, -0368 and -0369 (fixed in zip 9): closed 2026-12-24 by the Gridcraft sync, whose pin is on zip 9; GridTalk's own `zip` followed, and zip 3 is out of `Cargo.lock`. History: not applicable to GridTalk, checked 2026-11-11. All three are about extracting archives to disk (`ZipArchive::extract`, the stream extraction API: setuid bits, symlinks outside the target), and neither GridTalk nor the Gridcraft crates it uses (`xlsx`, `model`, `core`, `calc`, `formula`) call them; every package is read in memory. Audit tools still flag zip 3 because Gridcraft depends on it, so GridTalk's own `zip` (the unpacked-size pre-scan) stays on 3 to avoid building two versions. Waiting on upstream Gridcraft #2135 (zip 9); bump both when our Gridcraft pin is synced past it. No upstream PR from us: check the project's stance on AI-agent contributions first, and send at most one PR that is sure to pass

## Issue follow-ups (2026-11-12, [#34](https://github.com/sjvrensburg/GridTalk/issues/34)–[#37](https://github.com/sjvrensburg/GridTalk/issues/37))

- [x] Investigate carries more answers: a cell or range the question names is read by default (`ref_context` now defaults to on for adapters too, so a fresh adapter never reads less than none; an adapter's `ref_context = false` still turns it off), the column a question is about — a named cell's column or one whose heading it uses — is expanded, and workbook-scoped questions read `workbook_info`. All within the existing step budget: an asked-for what-if runs before the named-reference reads, the current question's refs and columns come before any carried in from the history, a citation is added only for a sheet that exists, and reads the budget drops are named in the prompt rather than silently missing. The model-chosen tool loop this left for later is decision 0006, below
- [x] Bench scores answers that are not a single value: a task may carry a `want` list (any one string, case-blind, that a tool result also carried — an echo of the question cannot pass), needs no `expected` when scored by `want`/`expected_text`, needs no `citation` (such tasks stay out of citation precision; the CARD prints `n/a`), and `kind` is a free string with no "unknown kind" warning. Mirrored in `scripts/hermit` (score, `prepare_data`, and `run` passing `selection`/`history` through)
- [x] Follow-ups and the selection reach the model: a follow-up is condensed against up to six earlier turns into a stand-alone query before searching (`gridtalk_index::standalone_query`, deterministic — no model round-trip) and the turns ride in the prompt; a selection is read (`expand` + `get_cells`) ahead of the search results. Surfaces: `investigate_with_context`, `gridtalk investigate --history-file/--selection`, bench task `history`/`selection` fields, and the UI chat pane (its own history, and its selection when the question points at it)
- [x] Sheet visibility: `SheetSnapshot::visibility` and the graph's sheet nodes carry `visible`/`hidden`/`veryHidden` from the file; `workbook_info`, MCP `open_workbook` and `graph_overview` report it, so "are there any hidden sheets?" can be answered, and an MCP client can count "the third tab" as the person does. Not done: `.ods` hidden sheets load as visible (Gridcraft's ODS reader does not read `table:display`; needs an upstream fix), and `investigate` reads `workbook_info` for a tab question but does not itself map an ordinal to the Nth visible sheet
- [x] The prompt can cite what a column reads (#39, #41, #42): `expand`, `gridtalk graph` and `gridtalk view` print every node with its range (`Node::cited_label`; a column with no heading prints its range in place of a name). `investigate` recognises references named in words (`cells J2:J98 on the Labour sheet`, `column J on the Labour tab`, `col J in labour`; sheet names in any case, quoted or bare, one typo tolerated) and reads a `Sheet!A1:B9` range whole, clipped to 200 cells. A labelled block (two columns, a text label in every row on the left, no heading or text on the right, at most 50 rows, labels unique) gets one node per value cell named by its label, so a formula reading two parameters names both; the invariant check's coverage rule now accepts a column covered by several such nodes together. Not done: a block with several value columns or a heading over its values keeps its column nodes

## The model chooses its own tool calls (2026-11-13, [#43](https://github.com/sjvrensburg/GridTalk/issues/43), [#44](https://github.com/sjvrensburg/GridTalk/issues/44), decision 0006)

- [x] `gridtalk-agent`: the tools, the planner and the loop are one library crate (`tools.rs` and `investigate.rs` moved out of `gridtalk-app`; `agent.rs` is new), used by the CLI, MCP, bench and the desktop UI
- [x] Cell addresses (#44): `get_cells` gives every cell its `address` in the JSON (plus `sheet`, `first_row`, `columns`), and its text prints one line per cell (`Labour!D2: E/012`) for up to 60 cells and one line per sheet row with each value after its column letter above that; `list_formulas` qualifies each formula with its sheet (`Labour!F2 = MONTH(B2) -> 3`, JSON `address`); `search`'s text shows the top of each hit's passage
- [x] Column patterns: `list_formulas` leads with one line per column holding three or more formulas — how many share the commonest shape (compared in R1C1 through Gridcraft's printer, so a formula filled down is one shape), which cells hold a different formula, and which hold a typed value where the column otherwise holds formulas (within the graph column, so a value typed over the first or last formula counts). JSON `columns`. Not done: a column that is mostly typed values is not described as typed over, and nothing compares patterns across columns or rows
- [x] Tool turns in `gridtalk-infer` (`turns.rs`): `ChatBackend::with_tool_session` opens a conversation and `ToolSession::turn` returns tool calls or the answer. The OpenAI-compatible backend sends function definitions and reads `tool_calls` (falling back from `tool_choice: "required"` to `"auto"` when an endpoint refuses it; a turn spent before any reply is an error). The local backend uses a text protocol held to a GBNF grammar built from the tools' schemas (one JSON call object, or `ANSWER:` and text), and keeps one llama.cpp context for the conversation so each turn evaluates only the new part of its prompt. The echo backend takes no tool turns
- [x] The loop (`agent::tool_loop`, reached through `investigate_run`): the planner opens with at most four calls, then the model chooses; first turn forced to a call (`first_call`; a call that could not run does not count), `max_steps` model calls and then an answer-only turn, each result cut to a share of the context, older results shortened only when the conversation outgrows it (by the backend's own token count where it has one, as the local backend does; then the planner's reads are cut back, then the oldest results removed, so a prompt is never longer than the context), repeated calls not re-run, bad calls answered with what was wrong, the answer's citations checked against what the results read or named (`Investigation::unread_citations`, a warning on the CLI). Adapter knobs `tool_loop` and `first_call`; `investigate --no-tool-loop`; `investigate --trace <file.jsonl>` writes every request, reply and tool call
- [x] Desktop chat uses the shared code: it had its own single-prompt path (search hits and the selection), and now runs the planner and the loop on its worker thread from a copy of the workbook, shows the tool call in progress, and offers the answer's citations as sources. Not done: the answer's text is not streamed into the chat, the UI writes no trace and each question builds its own evaluation cache. The graph and the index are shared with the chat and layout workers behind `Arc` (2026-11-13), so asking copies neither; a rebuild that starts while a question still holds the index works on its own copy, made on the rebuild's thread
- [x] Bench with a model in the loop: `TaskResult` records whether the tool results carried the answer and how many model turns were taken, the CARD adds a table by kind of question (passed, carried, mean tool calls, mean model turns), and `bench run --no-tool-loop` scores the fixed pipeline with the same backend
- [x] A local model whose chat template llama.cpp's built-in applier does not recognise (2026-11-13): the local backend now renders the GGUF's own template as Jinja through minijinja (`gridtalk-infer/src/jinja.rs`, with Python string methods and `raise_exception`) when the built-in applier refuses it, and adds no second start token when the template wrote one. Checked with Gemma 4 E4B and Spark-X2.6-4B, which both failed with "chat template: ffi error -1" before. Not done: a model with a strong native tool-call format can still write that format as its answer in the text protocol (Spark-X2.6-4B did, `<tool_call>…</tool_call>`, on one of three questions); through `llama-server --jinja` and its own tool parser it answered four of five questions
- [ ] Not done: the loop has been run by hand against one external model and one local model on small sheets, not measured on the 1,334-question set that motivated it; `scripts/hermit` passes no trace through

## Issue follow-ups (2026-11-13, [#47](https://github.com/sjvrensburg/GridTalk/issues/47)–[#50](https://github.com/sjvrensburg/GridTalk/issues/50))

- [x] The forced first call (#47): required only when the planner's opening read none of the workbook's content (cells, formulas, figures, problems, the sheet list; search hits and graph expansions do not count), or was cut to fit; `TrailStep::ok` tells. A reply that names a tool in markup (a model's own call format) is sent back instead of being taken as the answer, spending a step, and an answer-only last turn of markup says the model did not answer. Re-measured on the 1,334-question set with xls-faker's scripted stand-in (2026-11-13): 385 questions answer on the first turn, model turns fall from 3,317 to 2,932 (−12%) and tool calls from 2,154 to 1,764, with every answer sentence kept; counting graph expansions too saved 442 turns, but let Gemma 4 E2B answer a value lookup from a search score
- [x] `expand` on a range no node contains (#48): the nodes it overlaps are expanded, up to four (column nodes within one column, region nodes otherwise)
- [x] Text protocol over an endpoint (#49): `protocol = "text"` makes the OpenAI-compatible backend send `text_messages` with no `tools` field and read replies with `parse_text_turn`. Nothing holds the reply to the protocol's grammar there; Spark-X2.6-4B, which writes its own call format, did poorly that way
- [x] `workbook_info` (#50): sheets, then names and warnings, then each sheet's regions under it, every sheet's list cut evenly past about 3,800 characters with a note naming the sheet to ask for; an optional `sheet`; the loop's and the planner's cut notes say to use it

## Ideas from OfficeCLI and AionUi (2026-11-13)

Reviewed [OfficeCLI](https://github.com/iOfficeAI/OfficeCLI) and [AionUi](https://github.com/iOfficeAI/AionUi) (both Apache-2.0; credit them in a NOTICE if code or skill text is adapted). Both are built for agents that create and edit Office files, so their editing features (`set`/`add`, `batch`, template `merge`, `dump` round-trips, creating pivots), resident mode (MCP sessions and `EvalCache` already cover it), the single `command`-string MCP tool (it would undo decision 0006) and AionUi's workbook-to-Markdown conversion (drops formulas and structure) are not taken.

- [x] `issues` tool (2026-11-13): read-only workbook health checks in `gridtalk_graph::issues`, served by `tools.rs` to the planner, `tools call`, MCP and the tool loop. Errors: formulas that evaluate to an error starting there, references to a missing sheet, `#REF!` left in a formula, broken defined names (Excel's own `_xlnm.` names skipped). Warnings: errors passed on from a cell a formula reads (through Gridcraft's precedents), saved values that Gridcraft's recalculation disagrees with (volatile functions skipped), links to other workbooks (read from the formula text, since Gridcraft's parser does not take them), and numbers other than 0 and 1 written into a formula's arithmetic. Cells of one column with the same problem are one issue; an optional range limits the check. The planner runs it for questions about errors, broken, stale or hard-coded values. Modelled on OfficeCLI's `view issues`. Not done: numbers Excel's General format shows rounded (needs number formats from the kept Gridcraft workbook's styles), and a 100,000-row sheet takes about 0.4 s beyond the recalculation
- [x] `filter` tool (2026-11-13): the rows of a detected table whose columns meet every condition (`{"column", "op", "value"}`, joined by `and`; `=`, `!=`, `>`, `>=`, `<`, `<=`, `contains`), a column named by heading or letter, numbers compared as numbers and text ignoring case, formula cells by what they compute; rows come with their cells' addresses, up to 200 per call with the full count. The local backend's grammar builder now writes rules for arrays, objects and string enums (it forced any argument that was not a scalar into a string), so the nested `where` list works through the text protocol; checked with the Qwen 3.8 27B GGUF. Not done: dates compare as their serial numbers (a condition value written as a date does not match), conditions cannot be joined by `or`, and the planner never calls `filter` itself (the model chooses it in the tool loop)
- [x] `aggregate` tool (2026-11-13): over the rows of a table that meet `filter`'s conditions, a column's count, blanks, text (distinct), errors, sum, mean, and min and max with their cells; per group of another column (merged ignoring case, at most 100 groups); rows per group; or a profile of every column. `filter` and `aggregate` share one table reader (`TableRows` in `tools.rs`). Not done: no median, percentiles or distinct-value lists, one group-by column only, and dates add up as serial numbers
- [ ] Domain skills as reading rules: short adapter `skills/*.md` adapted from OfficeCLI's financial-model skill (blue text inputs, black formulas, green links to other sheets, red links to other files; inputs → calculations → outputs zones), to help pick a `what_if` input and explain a model's layout. Needs cell font colour available to the tools from the kept Gridcraft workbook. Keep each skill far shorter than OfficeCLI's (400–800 lines) so it fits a local model's context, and model-agnostic (decision 0006)

Smaller items:

- [x] "Did you mean …?" in tool errors (2026-11-13): `unknown_sheet` names the closest sheet and lists the sheets; `filter`'s `unknown_column` does the same for the table's columns. `tools::did_you_mean` takes a name within one edit (two past five letters), or the one name that starts with it or holds it as a word (`Type` for `Debt Type`); the planner's `edit_distance` moved into `tools.rs` to share it
- [ ] Keep tool schemas free of union types (`"type": [...]`): Gemini's function calling rejects them with HTTP 400 (OfficeCLI's finding); use `anyOf` if a union is ever needed. None today (checked 2026-11-13)
- [ ] `gridtalk mcp install <client>`: write the MCP config for Claude Code, Cursor or VS Code, as `officecli mcp claude` does
- [ ] Low priority: render a cited range to HTML for MCP clients that cannot show a grid

Deprioritised: macOS CI (decision 0004), the Tantivy swap, the HTTP MCP
transport, ODS formula import (needs upstream Gridcraft work) and an MCP
write path (a product decision, not a fix).

## Issue follow-ups (2026-11-14, [#60](https://github.com/sjvrensburg/GridTalk/issues/60)–[#64](https://github.com/sjvrensburg/GridTalk/issues/64))

- [x] Links to other workbooks (#60): a formula Gridcraft cannot parse because it reads another workbook (`=[1]Parameters!$B$2`) keeps the result the file saved as the cell's value (`calc.rs::settle_unparsed`), and what reads it is calculated from that. `get_cells`, `list_formulas`, `aggregate` and `what_if` then work downstream of a link, and `issues` keeps its `external_reference` warning. A link with no saved result still errors, as does any other formula that does not parse. Not done: a defined name that itself points at another workbook, and the text does not mark the value as saved
- [x] Auditing in one call (#61): `issues` also lists `typed_over_formula` and `different_formula` per column, the findings `list_formulas` reports, after the errors and ahead of the other warnings. `list_formulas` no longer names headings as typed values: a row of two or more text cells and no other kind (group headings, a heading repeated over a section) and, above the first formula, a row of numbers rising by a step (months, years) are headings, and a table's top rows of those are left out of the column's range. The rule is a heuristic over the table's own cells, not the graph's header detection, which misses two-row headings. Not done: a heading row whose cells are mixed text and numbers
- [x] Per-turn token budget (#62): adapter knob `turn_tokens` (default 1,536, 64 to 32,768), still held to a quarter of the window; in the trace's `session` event. Not done: the rerun of Spark and LFM3 with 4,096 tokens on the 145 dev tasks, which needs the models
- [x] Cut answers and ERROR reasons (#63): `Turn::stop` (`StopReason::Stop` or `Length`) from `finish_reason` on the OpenAI-compatible backend and from reaching `max_tokens` on llama.cpp; the tool loop appends "(answer cut at the turn's token limit)" (and streams it) and writes `"stop"` in the trace's `response`. The bench CARD has an `Error` column and a count of ERROR verdicts by reason. Not done: the fixed pipeline's answer, which has no stop reason
- [x] Bench scoring (#64): a `want` answer that repeats the tool results fails (`is_dump`), `want_all` tasks, and an "Against the echo floor" CARD section (`--no-floor` omits it). Mirrored in `scripts/hermit`. Not done: the "contradictions" proposal (an answer that also states a false premise; a deterministic judge cannot tell stating it from denying it), and the echo backend's score on the xls-faker dev tasks, which are not in this repository (on the demo workbook it falls from passing to failing; the 30% guide is unchecked)

## Gridcraft sync (2026-12-24, pin `75bd528`, after v0.20.0)

The pin moved 2,682 commits, from `632e4a1` (v0.16.0 plus 108). Checked before and after on ExcelGRAG's synthetic impairment workbook (`.xlsx`, `.xls`, `.ods`): `workbook_info`, `issues`, `graph_overview` and `gridtalk graph` print the same, apart from the wording of Gridcraft's `.xls` import warning.

- [x] API changes taken up in `gridtalk-graph`: defined names are written through `Workbook::names_mut` (Gridcraft now parses a definition when it is written), two new table fields, and two evaluation-only error variants. No other crate changed. Gridcraft's file readers now come from `storytold/craft-libs` crates at a git revision (13 packages in `Cargo.lock`), which cargo fetches on the first build
- [x] `.xlsb` opens with its formulas: ordinary, shared and array formulas, defined names and table references, decoded by Gridcraft (`craft-xlsx`). The graph, `list_formulas` and `what_if` work on it as on an `.xlsx`, and it saves as `.xlsx`. Gridcraft's own warning says what an XLSB import leaves out. Not done: a real Excel-written `.xlsb` has not been tried (the test builds its BIFF12 records in code); XLSB formatting is not imported, so a date shows as its serial number; a formula that reads another workbook comes in as its saved result
- [x] Lineage: Gridcraft's precedent walk now resolves defined names itself, so `lineage.rs` follows a name through its definition only for a formula Gridcraft flags dynamic (a name with relative references, names in a cycle, a chain past its depth limit), and drops the areas that repeats. Edges are as before. Not done: a relative name is still read as it is written, which is the cell it means only when used from A1; each formula resolves names through its own cache where a graph build could share one (`precedents_with`)
- [x] zip 9 (see Dependencies above)
- [ ] Links to other workbooks through Gridcraft: `Calc::recalc_all_with_saved_unavailable` keeps the saved result of a formula that needs another workbook or a function Gridcraft does not have, and says which cells and why. It could replace `calc.rs::settle_unparsed` and would also cover what that misses today, at the old pin too: a link whose sheet name is quoted (`'[1]Rate Table'!$B$2` parses as a sheet that does not exist, so it and what reads it are `#REF!`), and an add-in function with a saved result (`#NAME?`)
- Still waiting on upstream: `.ods` formulas (its ODS reader parses the formula text; Gridcraft does not map it yet) and `.ods` hidden sheets; structured references are still flagged dynamic, so they lift no edges
