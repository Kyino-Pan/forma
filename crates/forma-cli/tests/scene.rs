// Exercise the same file/CLI boundary that a desktop caller uses.
use serde_json::{json, Value};
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
};

fn cli(dir: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_forma"))
        .current_dir(dir)
        .args(args)
        .output()
        .unwrap()
}
fn ok(dir: &Path, args: &[&str]) -> String {
    let out = cli(dir, args);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).unwrap()
}
fn read_glb(path: PathBuf) -> (Value, Vec<u8>) {
    let bytes = fs::read(path).unwrap();
    let n = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
    (
        serde_json::from_slice(&bytes[20..20 + n]).unwrap(),
        bytes[28 + n..].to_vec(),
    )
}
fn save_glb(path: PathBuf, root: &Value, bin: &[u8]) {
    let mut j = serde_json::to_vec(root).unwrap();
    j.resize((j.len() + 3) & !3, b' ');
    let mut bytes = Vec::new();
    for w in [
        0x46546c67,
        2,
        (28 + j.len() + bin.len()) as u32,
        j.len() as u32,
        0x4e4f534a,
    ] {
        bytes.extend(w.to_le_bytes());
    }
    bytes.extend(j);
    bytes.extend((bin.len() as u32).to_le_bytes());
    bytes.extend(b"BIN\0");
    bytes.extend(bin);
    fs::write(path, bytes).unwrap();
}

#[test]
fn shared_mesh_can_be_edited_and_reopened_without_changing_its_other_instance() {
    let dir = std::env::temp_dir().join(format!("forma-scene-workflow-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("box.forma"), "a = box(2,2,2)").unwrap();
    fs::write(dir.join("tool.forma"), "c = box(4,4,2) | move(0,0,1)").unwrap();
    ok(&dir, &["eval", "--out", "base.glb", "box.forma"]);
    let (mut doc, bin) = read_glb(dir.join("base.glb"));
    doc["nodes"] = json!([{"name":"actor","children":[1]},{"name":"body","mesh":0},{"name":"other","mesh":0,"translation":[4,0,0]}]);
    doc["scenes"][0]["nodes"] = json!([0, 2]);
    save_glb(dir.join("cast.glb"), &doc, &bin);
    ok(
        &dir,
        &[
            "scene",
            "cast.glb",
            "--node",
            "actor",
            "--cut",
            "tool.forma",
            "--move",
            "0,1,2",
            "--out",
            "edit.glb",
        ],
    );
    let (edited, _) = read_glb(dir.join("edit.glb"));
    assert_eq!(edited["nodes"][0]["translation"], json!([0.0, 2.0, -1.0]));
    assert_ne!(edited["nodes"][1]["mesh"], edited["nodes"][2]["mesh"]);
    assert_eq!(edited["nodes"][2], doc["nodes"][2]);
    assert_eq!(edited["meshes"][0], doc["meshes"][0]);
    ok(
        &dir,
        &[
            "scene",
            "edit.glb",
            "--check",
            "--node",
            "actor",
            "--subdivide",
            "1",
            "--out",
            "sub.glb",
        ],
    );
    ok(
        &dir,
        &[
            "scene", "sub.glb", "--check", "--render", "sub.png", "--size", "64",
        ],
    );
    assert!(fs::read(dir.join("sub.png"))
        .unwrap()
        .starts_with(b"\x89PNG"));
    let before = fs::read(dir.join("edit.glb")).unwrap();
    assert!(!cli(
        &dir,
        &[
            "scene",
            "edit.glb",
            "--node",
            "missing",
            "--cut",
            "tool.forma",
            "--out",
            "edit.glb"
        ]
    )
    .status
    .success());
    assert_eq!(fs::read(dir.join("edit.glb")).unwrap(), before);
    fs::remove_dir_all(dir).unwrap();
}
