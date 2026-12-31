// SPDX-License-Identifier: Apache-2.0

//! The nearest neighbours of points in space, by a k-d tree (the merge of §1.7 step 2).

use bevy::math::DVec3;

/// The most points a leaf holds.
const LEAF: usize = 12;

/// A k-d tree over points, the indices split at their median along the longest side.
pub(super) struct Tree<'a> {
    points: &'a [DVec3],
    order: Vec<u32>,
    nodes: Vec<Node>,
}

enum Node {
    /// `order[start..end]`.
    Leaf(usize, usize),
    /// The axis, the value, the child above it; the one below is the next node.
    Split(usize, f64, usize),
}

impl<'a> Tree<'a> {
    pub(super) fn new(points: &'a [DVec3]) -> Self {
        let mut tree = Tree {
            points,
            order: (0..points.len() as u32).collect(),
            nodes: Vec::new(),
        };
        tree.split(0, points.len());
        tree
    }

    fn split(&mut self, start: usize, end: usize) {
        if end - start <= LEAF {
            self.nodes.push(Node::Leaf(start, end));
            return;
        }
        let points = self.points;
        let own = &mut self.order[start..end];
        let bounds = own.iter().map(|&i| points[i as usize]);
        let (lo, hi) = bounds.fold((DVec3::INFINITY, DVec3::NEG_INFINITY), |(lo, hi), p| {
            (lo.min(p), hi.max(p))
        });
        let side = hi - lo;
        let axis = (0..3).fold(0, |a, b| if side[b] > side[a] { b } else { a });
        let half = own.len() / 2;
        // The index breaks ties, so the tree depends on the points alone.
        let key = |i: &u32| points[*i as usize][axis];
        own.select_nth_unstable_by(half, |a, b| key(a).total_cmp(&key(b)).then(a.cmp(b)));
        let value = key(&own[half]);
        let node = self.nodes.len();
        self.nodes.push(Node::Leaf(0, 0));
        self.split(start, start + half);
        self.nodes[node] = Node::Split(axis, value, self.nodes.len());
        self.split(start + half, end);
    }

    /// The K points nearest point `i`, itself left out, the nearest first; fewer when there
    /// are fewer. Equal distances go by the index.
    pub(super) fn nearest<const K: usize>(&self, i: usize) -> impl Iterator<Item = usize> + use<K> {
        let mut found = [(f64::INFINITY, u32::MAX); K];
        self.search(0, i, &mut found);
        found
            .into_iter()
            .filter(|f| f.1 != u32::MAX)
            .map(|f| f.1 as usize)
    }

    fn search(&self, node: usize, i: usize, found: &mut [(f64, u32)]) {
        let p = self.points[i];
        match self.nodes[node] {
            Node::Leaf(start, end) => {
                for &j in &self.order[start..end] {
                    let new = (p.distance_squared(self.points[j as usize]), j);
                    let worst = found.len() - 1;
                    if j as usize == i || new >= found[worst] {
                        continue;
                    }
                    let at = found.partition_point(|f| *f < new);
                    found[at..].rotate_right(1);
                    found[at] = new;
                }
            }
            Node::Split(axis, value, above) => {
                let away = p[axis] - value;
                let (near, far) = if away < 0.0 {
                    (node + 1, above)
                } else {
                    (above, node + 1)
                };
                self.search(near, i, found);
                if away * away <= found[found.len() - 1].0 {
                    self.search(far, i, found);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::math::Rng;
    use super::*;

    #[test]
    fn nearest_is_what_a_full_search_finds() {
        let mut rng = Rng::new(3);
        // Coarse coordinates, so that many points and distances coincide.
        let mut x = || (rng.unit() * 12.0).floor();
        let points: Vec<DVec3> = (0..700).map(|_| DVec3::new(x(), x(), x())).collect();
        let tree = Tree::new(&points);
        for i in 0..points.len() {
            let mut all: Vec<(f64, usize)> = (0..points.len())
                .filter(|&j| j != i)
                .map(|j| (points[i].distance_squared(points[j]), j))
                .collect();
            all.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            let want: Vec<usize> = all[..4].iter().map(|a| a.1).collect();
            assert_eq!(tree.nearest::<4>(i).collect::<Vec<_>>(), want, "{i}");
        }
        let two = [DVec3::ZERO, DVec3::ZERO];
        assert_eq!(Tree::new(&two).nearest::<4>(1).collect::<Vec<_>>(), [0]);
    }
}
