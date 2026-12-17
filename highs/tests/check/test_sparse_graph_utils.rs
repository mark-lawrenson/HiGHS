//! Port of `check/TestSparseGraphUtils.cpp`.
use highs::ipm::basiclu::{lu_def::View, lu_dfs::lu_dfs};
use highs::ipm::ipx::sparse_utils::{augmenting_path, depth_first_search};
use highs::util::highs_int::HighsInt;
use highs::util::std_algo::{Mt19937, shuffle, uniform_real_distribution};

type Adjacency = Vec<Vec<HighsInt>>;

fn random_adjacency(
    n: usize,
    m: usize,
    density: f64,
    acyclic: bool,
    rng: &mut Mt19937,
) -> Adjacency {
    (0..n)
        .map(|j| {
            let first = if acyclic { j + 1 } else { 0 };
            let mut list: Vec<_> = (first as HighsInt..m as HighsInt)
                .filter(|_| uniform_real_distribution(0., 1., rng) < density)
                .collect();
            shuffle(&mut list, rng);
            list
        })
        .collect()
}
fn to_csc(adj: &Adjacency) -> (Vec<HighsInt>, Vec<HighsInt>) {
    let (mut ptr, mut idx) = (vec![0], vec![]);
    for list in adj {
        idx.extend_from_slice(list);
        ptr.push(idx.len() as HighsInt);
    }
    (ptr, idx)
}
fn check_reach(
    adj: &Adjacency,
    start: HighsInt,
    blocked: &[bool],
    acyclic: bool,
    out: &[HighsInt],
    newtop: HighsInt,
    top: HighsInt,
    marked: &[HighsInt],
    marker: HighsInt,
) {
    let mut seen = vec![false; adj.len()];
    let mut queue = std::collections::VecDeque::from([start]);
    seen[start as usize] = true;
    while let Some(i) = queue.pop_front() {
        for &next in &adj[i as usize] {
            let j = next as usize;
            if !seen[j] && !blocked[j] {
                seen[j] = true;
                queue.push_back(next);
            }
        }
    }
    assert!((0..=top).contains(&newtop));
    assert_eq!(out[newtop as usize], start);
    let mut pos = vec![-1; adj.len()];
    for k in newtop..top {
        let node = out[k as usize] as usize;
        assert!(node < adj.len());
        assert_eq!(pos[node], -1);
        pos[node] = k;
    }
    for u in 0..adj.len() {
        assert_eq!(pos[u] >= 0, seen[u] && !blocked[u]);
        assert_eq!(marked[u] == marker, blocked[u] || pos[u] >= 0);
        if acyclic && pos[u] >= 0 {
            for &v in &adj[u] {
                if pos[v as usize] >= 0 {
                    assert!(pos[u] < pos[v as usize]);
                }
            }
        }
    }
}

#[test]
fn ipx_depth_first_search() {
    let mut rng = Mt19937::new(20261126);
    for trial in 0..400 {
        let m = 1 + rng.next_u32() as usize % 50;
        let acyclic = trial % 2 == 0;
        let use_map = trial % 3 == 0;
        let cols = random_adjacency(
            m,
            m,
            if trial % 4 == 0 { 0.02 } else { 0.15 },
            acyclic,
            &mut rng,
        );
        let mut map = vec![0; m];
        let mut adj = vec![vec![]; m];
        for i in 0..m {
            map[i] = if !use_map {
                i as HighsInt
            } else if rng.next_u32() % 4 == 0 {
                -1
            } else if acyclic {
                i as HighsInt
            } else {
                (rng.next_u32() % m as u32) as HighsInt
            };
            if map[i] >= 0 {
                adj[i] = cols[map[i] as usize].clone();
            }
        }
        let (ap, ai) = to_csc(&cols);
        let mut marked: Vec<_> = (0..m)
            .map(|_| if rng.next_u32() % 5 == 0 { 3 } else { -1 })
            .collect();
        let (mut stack, mut work, mut top) = (vec![-7; m], vec![-7; m], m as HighsInt);
        let mut order: Vec<_> = (0..top).collect();
        shuffle(&mut order, &mut rng);
        for start in order {
            if marked[start as usize] == 3 {
                continue;
            }
            let blocked: Vec<_> = marked.iter().map(|&x| x == 3).collect();
            let before = stack[top as usize..].to_vec();
            let newtop = depth_first_search(
                start,
                &ap,
                &ai,
                use_map.then_some(&map),
                top,
                &mut stack,
                &mut marked,
                3,
                &mut work,
            );
            check_reach(
                &adj, start, &blocked, acyclic, &stack, newtop, top, &marked, 3,
            );
            assert_eq!(before, stack[top as usize..]);
            top = newtop;
        }
    }
}

fn maximum_matching_size(cols: &Adjacency, excluded: &[bool]) -> usize {
    fn augment(
        cols: &Adjacency,
        excluded: &[bool],
        matching: &mut [HighsInt],
        seen: &mut [HighsInt],
        col: HighsInt,
        stamp: HighsInt,
    ) -> bool {
        for &row in &cols[col as usize] {
            let r = row as usize;
            if excluded[r] || seen[r] == stamp {
                continue;
            }
            seen[r] = stamp;
            if matching[r] < 0 || augment(cols, excluded, matching, seen, matching[r], stamp) {
                matching[r] = col;
                return true;
            }
        }
        false
    }
    let mut matching = vec![-1; excluded.len()];
    let mut seen = matching.clone();
    (0..cols.len() as HighsInt)
        .filter(|&j| augment(cols, excluded, &mut matching, &mut seen, j, j))
        .count()
}

#[test]
fn ipx_augmenting_path() {
    let mut rng = Mt19937::new(17);
    for trial in 0..400 {
        let m = 1 + rng.next_u32() as usize % 40;
        let n = 1 + rng.next_u32() as usize % 50;
        let cols = random_adjacency(
            n,
            m,
            if trial % 3 == 0 { 0.03 } else { 0.12 },
            false,
            &mut rng,
        );
        let (ap, ai) = to_csc(&cols);
        let excluded: Vec<_> = (0..m).map(|_| rng.next_u32() % 6 == 0).collect();
        let mut matching: Vec<_> = excluded.iter().map(|&x| if x { -2 } else { -1 }).collect();
        let mut cheap = ap[..n].to_vec();
        let mut marked = vec![-1; n];
        let (mut w, mut w2, mut w3) = (vec![0; m], vec![0; m + 1], vec![0; m + 1]);
        let mut order: Vec<_> = (0..n as HighsInt).collect();
        shuffle(&mut order, &mut rng);
        let mut count = 0;
        for start in order {
            let before = matching.clone();
            let matched = augmenting_path(
                start,
                &ap,
                &ai,
                &mut matching,
                &mut cheap,
                &mut marked,
                &mut w,
                &mut w2,
                &mut w3,
            );
            let mut rows = vec![0; n];
            for (i, &j) in matching.iter().enumerate() {
                if excluded[i] {
                    assert_eq!(j, -2);
                    continue;
                }
                assert!(j >= -1);
                if j >= 0 {
                    assert!(cols[j as usize].contains(&(i as HighsInt)));
                    rows[j as usize] += 1;
                }
            }
            assert!(rows.iter().all(|&r| r <= 1));
            for &j in &before {
                if j >= 0 {
                    assert_eq!(rows[j as usize], 1);
                }
            }
            assert_eq!(matched, rows[start as usize] == 1);
            if !matched {
                assert_eq!(matching, before);
            }
            count += matched as usize;
            for j in 0..n {
                assert!((ap[j]..=ap[j + 1]).contains(&cheap[j]));
                for p in ap[j]..cheap[j] {
                    assert_ne!(matching[ai[p as usize] as usize], -1);
                }
            }
        }
        assert_eq!(count, maximum_matching_size(&cols, &excluded));
    }
}

#[test]
fn basiclu_lu_dfs() {
    let mut rng = Mt19937::new(4242);
    for trial in 0..400 {
        let m = 1 + rng.next_u32() as usize % 50;
        let acyclic = trial % 2 == 0;
        let use_end = trial % 4 < 2;
        let adj = random_adjacency(
            m,
            m,
            if trial % 3 == 0 { 0.02 } else { 0.15 },
            acyclic,
            &mut rng,
        );
        let mut order: Vec<_> = (0..m).collect();
        shuffle(&mut order, &mut rng);
        let (mut begin, mut end, mut index) = (vec![0; m], vec![0; m], vec![]);
        for j in order {
            begin[j] = index.len() as HighsInt;
            index.extend_from_slice(&adj[j]);
            end[j] = index.len() as HighsInt;
            if !use_end {
                index.push(-1);
            }
        }
        if index.is_empty() {
            index.push(-1);
        }
        let mut marked: Vec<_> = (0..m)
            .map(|_| if rng.next_u32() % 5 == 0 { 5 } else { -1 })
            .collect();
        let (mut xi, mut stack, mut top) = (vec![-7; m], vec![0; m], m as HighsInt);
        for start in 0..m as HighsInt {
            let blocked: Vec<_> = marked.iter().map(|&x| x == 5).collect();
            let before = xi[top as usize..].to_vec();
            let old = marked.clone();
            let newtop = lu_dfs(
                start,
                View::Input(&begin),
                if use_end {
                    View::Input(&end)
                } else {
                    View::Missing
                },
                View::Input(&index),
                top,
                View::of(&mut xi),
                View::of(&mut stack),
                View::of(&mut marked),
                5,
            );
            if blocked[start as usize] {
                assert_eq!(newtop, top);
                assert_eq!(marked, old);
            } else {
                check_reach(&adj, start, &blocked, acyclic, &xi, newtop, top, &marked, 5);
            }
            assert_eq!(before, xi[top as usize..]);
            top = newtop;
        }
    }
}
