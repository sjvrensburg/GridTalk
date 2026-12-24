//! Formula lineage: which cells each formula reads, as Gridcraft's
//! parser and dependency analysis see them, mapped onto the lifted
//! graph's region and column nodes.
//!
//! Gridcraft resolves sheet qualifiers, 3D spans (`Jan:Mar!A2` reads
//! A2 on every sheet from Jan to Mar), whole rows and columns, ranges
//! whose ends carry their own sheet, and defined names (a sheet's own
//! name before the workbook's, names that refer to names). Some names
//! it leaves alone and flags the formula dynamic instead: a name with
//! relative references, names in a cycle, a chain past its depth
//! limit. For a formula it flags dynamic, the names are also followed
//! here, through their own formulas, so those still give the edges
//! they did before Gridcraft resolved names. A relative name is read
//! as its definition is written, which is the cell it means only when
//! used from A1. A formula Gridcraft cannot parse falls back to
//! GridTalk's lexical extractor, so it still contributes the edges it
//! did before.

use crate::{
    formula_refs_qualified_on, gridcraft_names, sheet_name_eq, Graph, NodeKind, WorkbookSnapshot,
};
use gridcraft_core::RangeRef as GcRange;
use gridcraft_formula::Expr;
use std::collections::HashSet;

/// One area a formula reads: a snapshot sheet index and an inclusive
/// 0-based rectangle (r0, c0, r1, c1).
pub type Area = (usize, Bounds);

/// How deep the fallback follows names that refer to other names.
const MAX_NAME_DEPTH: usize = 8;

/// Resolves formula precedents for one snapshot.
pub struct Lineage {
    /// The snapshot's sheets (names only) and defined names: all that
    /// precedent resolution reads.
    wb: gridcraft_model::Workbook,
}

impl Lineage {
    pub fn new(snapshot: &WorkbookSnapshot) -> Self {
        let mut wb = gridcraft_model::Workbook::new();
        wb.sheets = snapshot
            .sheets
            .iter()
            .map(|s| std::sync::Arc::new(gridcraft_model::Sheet::new(s.name.clone())))
            .collect();
        *wb.names_mut() = gridcraft_names(snapshot);
        Lineage { wb }
    }

    /// The areas a formula on sheet `sheet` reads. `expr` has no
    /// leading `=`.
    pub fn areas(&self, snapshot: &WorkbookSnapshot, sheet: usize, expr: &str) -> Vec<Area> {
        let mut out = Vec::new();
        match gridcraft_formula::parse(expr.strip_prefix('=').unwrap_or(expr)) {
            Ok(e) => {
                let mut expanded = HashSet::new();
                self.collect(sheet, &e, 0, &mut expanded, &mut out);
                if !expanded.is_empty() {
                    // Following a name here repeats the areas Gridcraft
                    // had already found through it.
                    let mut seen = HashSet::new();
                    out.retain(|a| seen.insert(*a));
                }
            }
            Err(_) => {
                // Unparseable: keep the lexical extractor's cells.
                let home = snapshot.sheets.get(sheet).map(|s| s.name.as_str());
                for q in formula_refs_qualified_on(expr, home) {
                    let target = match &q.sheet {
                        None => Some(sheet),
                        Some(name) => snapshot
                            .sheets
                            .iter()
                            .position(|s| sheet_name_eq(&s.name, name)),
                    };
                    if let Some(t) = target {
                        out.push((t, (q.row, q.col, q.row, q.col)));
                    }
                }
            }
        }
        out
    }

    /// Gridcraft's areas for `e`, and, when it flags `e` dynamic, the
    /// areas of the names in it, followed through their definitions.
    ///
    /// `expanded`: the names already followed for this formula. A name
    /// resolves to the same areas wherever it appears (always from the
    /// formula's sheet), so each is expanded once: repeated or cyclic
    /// names cannot multiply the work.
    fn collect(
        &self,
        sheet: usize,
        e: &Expr,
        depth: usize,
        expanded: &mut HashSet<String>,
        out: &mut Vec<Area>,
    ) {
        let (areas, dynamic) = gridcraft_calc::eval::precedents(&self.wb, sheet, e);
        out.extend(areas.into_iter().map(|a| (a.sheet, bounds(a.range))));
        // Not dynamic: Gridcraft resolved every name in `e`.
        if !dynamic || depth >= MAX_NAME_DEPTH {
            return;
        }
        let mut names: Vec<&str> = Vec::new();
        e.walk(&mut |x| {
            if let Expr::Name(n) = x {
                names.push(n);
            }
        });
        for name in names {
            if !expanded.insert(name.to_ascii_lowercase()) {
                continue;
            }
            if let Some(def) = self.name(sheet, name) {
                if let Ok(target) = gridcraft_formula::parse(def.strip_prefix('=').unwrap_or(def)) {
                    self.collect(sheet, &target, depth + 1, expanded, out);
                }
            }
        }
    }

    /// A defined name's formula as seen from `sheet`: a name scoped
    /// to that sheet wins over a workbook-scoped one.
    fn name(&self, sheet: usize, name: &str) -> Option<&str> {
        let matches = |n: &&gridcraft_model::DefinedName| n.name.eq_ignore_ascii_case(name);
        self.wb
            .names
            .iter()
            .filter(matches)
            .find(|n| n.scope == Some(sheet))
            .or_else(|| {
                self.wb
                    .names
                    .iter()
                    .filter(matches)
                    .find(|n| n.scope.is_none())
            })
            .map(|n| n.formula.as_str())
    }
}

/// A formula's shape with its position taken out: the R1C1 form of
/// `expr` as it stands in the cell at 0-based (`row`, `col`). Two
/// cells whose formulas were filled down from one another give the
/// same text (`=B2*C2` in D2 and `=B3*C3` in D3 are both
/// `RC[-2]*RC[-1]`), so a cell that breaks a column's pattern can be
/// told apart. `None` when the formula does not parse.
pub fn formula_pattern(expr: &str, row: usize, col: usize) -> Option<String> {
    let parsed = gridcraft_formula::parse(expr.strip_prefix('=').unwrap_or(expr)).ok()?;
    Some(gridcraft_formula::print_r1c1(
        &parsed,
        gridcraft_core::CellRef::new(row as u32, col as u32),
    ))
}

fn bounds(r: GcRange) -> Bounds {
    (
        r.start.row as usize,
        r.start.col as usize,
        r.end.row as usize,
        r.end.col as usize,
    )
}

fn intersects(a: Bounds, b: Bounds) -> bool {
    a.0 <= b.2 && b.0 <= a.2 && a.1 <= b.3 && b.1 <= a.3
}

fn contains(outer: Bounds, inner: Bounds) -> bool {
    outer.0 <= inner.0 && outer.1 <= inner.1 && outer.2 >= inner.2 && outer.3 >= inner.3
}

type Bounds = (usize, usize, usize, usize);

/// A region node with the column nodes inside it.
struct RegionNodes {
    id: usize,
    bounds: Bounds,
    columns: Vec<(usize, Bounds)>,
}

/// The region and column nodes of each snapshot sheet, for mapping
/// areas onto the graph.
pub struct AreaNodes {
    /// Per snapshot sheet: its regions, each with its columns.
    sheets: Vec<Vec<RegionNodes>>,
    /// Per snapshot sheet: every region and column node (id, is a
    /// column, bounds), for the invariant check's independent rule.
    flat: Vec<Vec<(usize, bool, Bounds)>>,
    /// Per snapshot sheet, per sheet column: the nodes whose span holds
    /// that column (indices into `flat`), so the coverage rule looks at
    /// a column's few nodes instead of every node on the sheet.
    by_column: Vec<Vec<Vec<usize>>>,
    /// Per snapshot sheet: whether two of its regions overlap (the
    /// bounding boxes of separate components can). There a column can
    /// hold cells a more specific node of another region also holds.
    overlapping: Vec<bool>,
}

impl AreaNodes {
    pub fn new(snapshot: &WorkbookSnapshot, g: &Graph) -> Self {
        let mut sheets: Vec<Vec<RegionNodes>> =
            (0..snapshot.sheets.len()).map(|_| Vec::new()).collect();
        let mut flat: Vec<Vec<(usize, bool, Bounds)>> = vec![Vec::new(); snapshot.sheets.len()];
        let mut columns = Vec::new();
        for n in &g.nodes {
            if !matches!(n.kind, NodeKind::Column | NodeKind::Region) {
                continue;
            }
            let Some(r) = &n.range else {
                continue;
            };
            let Some(i) = snapshot
                .sheets
                .iter()
                .position(|s| sheet_name_eq(&s.name, &r.sheet))
            else {
                continue;
            };
            let b = (r.r0, r.c0, r.r1, r.c1);
            flat[i].push((n.id, n.kind == NodeKind::Column, b));
            match n.kind {
                NodeKind::Region => sheets[i].push(RegionNodes {
                    id: n.id,
                    bounds: b,
                    columns: Vec::new(),
                }),
                _ => columns.push((i, n.id, b)),
            }
        }
        for (i, id, b) in columns {
            match sheets[i].iter_mut().find(|reg| contains(reg.bounds, b)) {
                Some(reg) => reg.columns.push((id, b)),
                // A column outside every region stands on its own.
                None => sheets[i].push(RegionNodes {
                    id,
                    bounds: b,
                    columns: Vec::new(),
                }),
            }
        }
        let overlapping = sheets
            .iter()
            .map(|regs| {
                regs.iter()
                    .enumerate()
                    .any(|(i, a)| regs[i + 1..].iter().any(|b| intersects(a.bounds, b.bounds)))
            })
            .collect();
        let by_column = flat
            .iter()
            .map(|nodes| {
                let width = nodes.iter().map(|&(_, _, b)| b.3 + 1).max().unwrap_or(0);
                let mut cols = vec![Vec::new(); width];
                for (i, &(_, _, b)) in nodes.iter().enumerate() {
                    for col in &mut cols[b.1..=b.3] {
                        col.push(i);
                    }
                }
                cols
            })
            .collect();
        AreaNodes {
            sheets,
            flat,
            overlapping,
            by_column,
        }
    }

    /// The nodes an area reads: every column node it touches, and a
    /// region it touches through none of its columns. A region's
    /// columns partition it, so a column is the most specific node of
    /// the cells it holds. On a sheet whose regions overlap, a cell can
    /// lie in columns of two regions; there the most specific node
    /// wins, by the coverage rule.
    pub fn nodes(&self, area: &Area, out: &mut Vec<usize>) {
        if self.overlapping.get(area.0).copied().unwrap_or(false) {
            self.nodes_by_coverage(area, out);
            return;
        }
        let Some(regions) = self.sheets.get(area.0) else {
            return;
        };
        let rect = area.1;
        for reg in regions {
            if !intersects(reg.bounds, rect) {
                continue;
            }
            let before = out.len();
            out.extend(
                reg.columns
                    .iter()
                    .filter(|(_, b)| intersects(*b, rect))
                    .map(|(id, _)| *id),
            );
            if out.len() == before {
                out.push(reg.id);
            }
        }
    }

    /// The same set by a different rule, for the invariant check: a
    /// node is read when the area touches it and some column of that
    /// overlap is not covered, across the overlap's rows, by a more
    /// specific node (smaller, or a column the size of its region).
    pub fn nodes_by_coverage(&self, area: &Area, out: &mut Vec<usize>) {
        let (Some(nodes), Some(by_column)) = (self.flat.get(area.0), self.by_column.get(area.0))
        else {
            return;
        };
        let rect = area.1;
        let size = |b: Bounds| (b.2 - b.0 + 1) as u128 * (b.3 - b.1 + 1) as u128;
        for &(id, column, b) in nodes {
            if !intersects(b, rect) {
                continue;
            }
            let overlap = (
                b.0.max(rect.0),
                b.1.max(rect.1),
                b.2.min(rect.2),
                b.3.min(rect.3),
            );
            let more_specific = |other_column: bool, ob: Bounds| {
                size(ob) < size(b) || (size(ob) == size(b) && other_column && !column)
            };
            // A column of the overlap is covered when more specific
            // nodes span it across all the overlap's rows, together:
            // a labelled block's value cells cover their region's
            // column one row each. Only the nodes on that column can.
            let mut spans: Vec<(usize, usize)> = Vec::new();
            let uncovered = (overlap.1..=overlap.3).any(|col| {
                spans.clear();
                spans.extend(by_column[col].iter().filter_map(|&j| {
                    let (other, oc, ob) = nodes[j];
                    (other != id && more_specific(oc, ob) && ob.0 <= overlap.2 && ob.2 >= overlap.0)
                        .then_some((ob.0, ob.2))
                }));
                spans.sort_unstable();
                // Sweep the overlap's rows: each span must start at or
                // before the first row not yet covered.
                let mut next = overlap.0;
                for &(s, e) in &spans {
                    if s > next {
                        break;
                    }
                    if e >= next {
                        match e.checked_add(1) {
                            Some(n) => next = n,
                            None => return false,
                        }
                    }
                    if next > overlap.2 {
                        break;
                    }
                }
                next <= overlap.2
            });
            if uncovered {
                out.push(id);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{build_graph, parse_delimited};

    /// The coverage rule cell by cell: every node on the sheet is
    /// scanned for each cell of each node the area touches.
    fn coverage_by_scan(an: &AreaNodes, area: &Area) -> Vec<usize> {
        let mut out = Vec::new();
        let nodes = &an.flat[area.0];
        let rect = area.1;
        let size = |b: Bounds| (b.2 - b.0 + 1) as u128 * (b.3 - b.1 + 1) as u128;
        for &(id, column, b) in nodes {
            if !intersects(b, rect) {
                continue;
            }
            let overlap = (
                b.0.max(rect.0),
                b.1.max(rect.1),
                b.2.min(rect.2),
                b.3.min(rect.3),
            );
            let more_specific =
                |oc: bool, ob: Bounds| size(ob) < size(b) || (size(ob) == size(b) && oc && !column);
            let smaller: Vec<Bounds> = nodes
                .iter()
                .filter(|&&(o, oc, ob)| o != id && more_specific(oc, ob) && intersects(ob, overlap))
                .map(|&(_, _, ob)| ob)
                .collect();
            if (overlap.1..=overlap.3).any(|col| {
                (overlap.0..=overlap.2).any(|row| {
                    !smaller
                        .iter()
                        .any(|ob| ob.1 <= col && col <= ob.3 && ob.0 <= row && row <= ob.2)
                })
            }) {
                out.push(id);
            }
        }
        out
    }

    #[test]
    fn the_column_index_gives_the_scans_answer_for_every_small_area() {
        let layouts = [
            // Two regions separated by a gap, one a single column.
            "A,B,,D\n1,2,,4\n3,4,,5\n,,,\nX,,,\n7,,,\n",
            // An inverted U around a lone value: overlapping boxes.
            "H1,H2,H3,H4,H5\n1,,,,2\n3,,9,,4\n5,,,,6\n7,,,,8\n",
            // A header-only row over ragged data.
            "P,Q,R\n1\n2,3\n,,4\n",
            // Labelled blocks: one node per value cell, under a title
            // and without one.
            "Assumptions,,,\nRate,0.3,,Min,50\nWeight,0.7,,Max,90\nCap,,,,\n",
        ];
        // One workbook, a layout per sheet in a different order from
        // the list, and an empty sheet (no nodes) between them, so a
        // per-sheet index mix-up would give one sheet another's nodes.
        let mut wb = parse_delimited("d", "Overlap", layouts[1], ',');
        wb.sheets
            .push(crate::SheetSnapshot::new("Empty", Vec::new()));
        for (name, csv) in [
            ("Gaps", layouts[0]),
            ("Ragged", layouts[2]),
            ("Labelled", layouts[3]),
        ] {
            wb.sheets
                .extend(parse_delimited("d", name, csv, ',').sheets);
        }
        let (g, violations) = build_graph(&wb);
        assert!(violations.is_empty(), "{violations:?}");
        let an = AreaNodes::new(&wb, &g);
        assert!(an.flat[1].is_empty() && an.by_column[1].is_empty());
        let node_sheet = |id: usize| {
            g.nodes
                .iter()
                .find(|n| n.id == id)
                .and_then(|n| n.range.as_ref())
                .map(|r| r.sheet.clone())
        };
        let mut nonempty = 0;
        for (sheet, snapshot) in wb.sheets.iter().enumerate() {
            for r0 in 0..7 {
                for r1 in r0..7 {
                    for c0 in 0..6 {
                        for c1 in c0..6 {
                            let area = (sheet, (r0, c0, r1, c1));
                            let mut fast = Vec::new();
                            an.nodes_by_coverage(&area, &mut fast);
                            assert_eq!(
                                fast,
                                coverage_by_scan(&an, &area),
                                "{} {area:?}",
                                snapshot.name
                            );
                            // Every node found lies on the area's sheet.
                            for id in &fast {
                                assert_eq!(
                                    node_sheet(*id).as_deref(),
                                    Some(snapshot.name.as_str())
                                );
                            }
                            nonempty += usize::from(!fast.is_empty());
                        }
                    }
                }
            }
        }
        assert!(nonempty > 0);
        // An area on a sheet past the end finds nothing.
        let mut none = Vec::new();
        an.nodes_by_coverage(&(wb.sheets.len(), (0, 0, 3, 3)), &mut none);
        assert!(none.is_empty());
    }
}
