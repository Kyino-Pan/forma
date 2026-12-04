//! Reconstruct a planar boolean cap from the actual oriented boundary of the
//! retained surface. Never accept a replacement that fails closed-solid checks.
use super::document::Result;
use forma_core::{
    curves::{poly_area_2d, pt_in_poly_2d, triangulate_polygon_with_holes_2d},
    math::Vec3,
    PolyMesh,
};
use std::collections::BTreeMap;

pub fn repair(mesh: &mut PolyMesh) -> Result<()> {
    let cap = mesh
        .faces
        .iter()
        .enumerate()
        .filter(|(_, f)| f.lineage == 0)
        .map(|(i, _)| i)
        .max_by(|a, b| mesh.face_area(*a).total_cmp(&mesh.face_area(*b)))
        .ok_or("boolean produced an open surface")?;
    let origin = mesh.verts[mesh.faces[cap].verts[0]];
    let normal = mesh.face_normal(cap);
    let tol = 1e-6 * mesh.aabb().size().len();
    for f in mesh.faces.iter().filter(|f| f.lineage == 0) {
        if f.verts
            .iter()
            .any(|&v| (mesh.verts[v] - origin).dot(normal).abs() > tol)
        {
            return Err("boolean did not produce a closed result; cap is not planar".into());
        }
    }
    mesh.faces.retain(|f| f.lineage != 0);
    fill(mesh, origin, normal)?;
    Ok(())
}

fn fill(mesh: &mut PolyMesh, origin: Vec3, normal: Vec3) -> Result<()> {
    let tol = 1e-8 * mesh.aabb().size().len().max(1.);
    let mut edges = BTreeMap::<(usize, usize), i32>::new();
    for face in &mesh.faces {
        for (a, b) in face
            .verts
            .iter()
            .copied()
            .zip(face.verts.iter().copied().cycle().skip(1))
        {
            if (mesh.verts[a] - origin).dot(normal).abs() > tol
                || (mesh.verts[b] - origin).dot(normal).abs() > tol
            {
                continue;
            }
            *edges.entry((a.min(b), a.max(b))).or_default() += if a < b { 1 } else { -1 };
        }
    }
    let mut next = BTreeMap::new();
    for ((a, b), dir) in edges {
        if dir != 0 {
            let (a, b) = if dir == 1 {
                (b, a)
            } else if dir == -1 {
                (a, b)
            } else {
                return Err("ambiguous cut boundary".into());
            };
            if (mesh.verts[a] - origin).dot(normal).abs() > tol || next.insert(a, b).is_some() {
                return Err("branched or non-planar cut boundary".into());
            }
        }
    }
    let helper = if normal.x.abs() < 0.8 {
        Vec3::new(1., 0., 0.)
    } else {
        Vec3::new(0., 1., 0.)
    };
    let u = normal.cross(helper).normalized();
    let v = normal.cross(u);
    let mut rings = vec![];
    while let Some((&first, _)) = next.first_key_value() {
        let mut ids = vec![];
        let mut point = first;
        loop {
            ids.push(point);
            point = next.remove(&point).ok_or("open cut contour")?;
            if point == first {
                break;
            }
        }
        let pts: Vec<_> = ids
            .iter()
            .map(|&i| {
                let p = mesh.verts[i] - origin;
                (p.dot(u), p.dot(v))
            })
            .collect();
        if pts.len() < 3 {
            return Err("degenerate cut contour".into());
        }
        let area = poly_area_2d(&pts);
        rings.push((area, pts, ids));
    }
    let mut grouped: BTreeMap<usize, Vec<_>> = BTreeMap::new();
    for (i, (area, pts, ids)) in rings.iter().enumerate() {
        if *area > 0. {
            grouped.entry(i).or_default();
        } else {
            let (parent, _) = rings
                .iter()
                .enumerate()
                .filter(|(_, r)| r.0 > 0. && pt_in_poly_2d(pts[0], &r.1))
                .min_by(|(_, a), (_, b)| a.0.total_cmp(&b.0))
                .ok_or("cut hole has no outer boundary")?;
            grouped
                .entry(parent)
                .or_default()
                .push((pts.clone(), ids.clone()));
        }
    }
    for (id, holes) in grouped {
        for tri in triangulate_polygon_with_holes_2d(&rings[id].1, &rings[id].2, &holes) {
            let f = mesh.add_face(tri.to_vec(), 1, None);
            mesh.faces[f].lineage = 0;
        }
    }
    Ok(())
}

// If a convex tool contains the mesh in all but one of its half-spaces, the
// exact difference/intersection reduces to clipping against that one plane.
pub fn single_plane(
    mesh: &PolyMesh,
    tool: &PolyMesh,
    op: forma_core::boolean::BoolOp,
) -> Result<Option<PolyMesh>> {
    use forma_core::boolean::BoolOp;
    if mesh.faces.is_empty() || op == BoolOp::Union || tool.faces.len() > 64 {
        return Ok(None);
    }
    let tol = 1e-10 * tool.aabb().size().len().max(1.);
    let mut boundary: Option<(Vec3, Vec3)> = None;
    for (i, f) in tool.faces.iter().enumerate() {
        let n = tool.face_normal(i);
        let p = tool.verts[f.verts[0]];
        if tool.verts.iter().any(|v| (*v - p).dot(n) > tol) {
            return Ok(None);
        }
        if !mesh.verts.iter().any(|v| (*v - p).dot(n) > tol) {
            continue;
        }
        if let Some((q, m)) = boundary {
            if m.dot(n) < 1. - 1e-10 || (p - q).dot(m).abs() > tol {
                return Ok(None);
            }
        } else {
            boundary = Some((p, n));
        }
    }
    let Some((p, n)) = boundary else {
        return Ok(None);
    };
    let outward = if op == BoolOp::Difference { n * -1. } else { n };
    let dist: Vec<_> = mesh
        .verts
        .iter()
        .map(|v| {
            let d = (*v - p).dot(outward);
            if d.abs() < tol {
                0.
            } else {
                d
            }
        })
        .collect();
    let mut out = PolyMesh::new();
    out.verts = mesh.verts.clone();
    let mut cuts = std::collections::HashMap::new();
    for f in &mesh.faces {
        let mut polygon = Vec::with_capacity(4);
        for (a, b) in f
            .verts
            .iter()
            .copied()
            .zip(f.verts.iter().copied().cycle().skip(1))
        {
            if dist[a] <= 0. {
                polygon.push(a);
            }
            if (dist[a] < 0. && dist[b] > 0.) || (dist[a] > 0. && dist[b] < 0.) {
                let v = *cuts.entry((a.min(b), a.max(b))).or_insert_with(|| {
                    let q = mesh.verts[a].lerp(mesh.verts[b], dist[a] / (dist[a] - dist[b]));
                    out.add_vert(q - outward * (q - p).dot(outward))
                });
                polygon.push(v);
            }
        }
        for i in 1..polygon.len().saturating_sub(1) {
            let face = out.add_face(vec![polygon[0], polygon[i], polygon[i + 1]], 1, None);
            out.faces[face].lineage = f.lineage;
        }
    }
    if !cuts.is_empty() {
        fill(&mut out, p, outward)?;
    }
    out.compact_unused_verts();
    Ok(Some(out))
}
