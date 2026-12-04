use super::document::{number, offset, slice, Document, Result};
use meshopt_rs::{index::buffer::decode_index_buffer, vertex::buffer::decode_vertex_buffer};
use serde_json::Value;
use std::rc::Rc;

enum View<'a> {
    Borrowed(&'a [u8]),
    Decoded(Vec<u8>),
    Shared(Rc<Vec<u8>>),
}
impl std::ops::Deref for View<'_> {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            Self::Borrowed(b) => b,
            Self::Decoded(b) => b,
            Self::Shared(b) => b,
        }
    }
}

fn decoded_vertices<const N: usize>(n: usize, src: &[u8]) -> Result<Vec<u8>> {
    let mut output = vec![[0u8; N]; n];
    decode_vertex_buffer(&mut output, src).map_err(|e| format!("meshopt vertex decode: {e:?}"))?;
    Ok(output.into_flattened())
}

pub struct Accessor<'a> {
    bytes: View<'a>,
    start: usize,
    stride: usize,
    pub count: usize,
    component: usize,
    width: usize,
    normalized: bool,
}

impl Document {
    fn view(&self, id: usize) -> Result<View<'_>> {
        let v = &self.root["bufferViews"][id];
        let size = number(v, "byteLength")?;
        let ext = &v["extensions"]["EXT_meshopt_compression"];
        if ext.is_null() {
            if number(v, "buffer")? != 0 {
                return Err("external buffer is not embedded".into());
            }
            return Ok(View::Borrowed(slice(&self.bin, offset(v)?, size)?));
        }
        if number(ext, "buffer")? != 0 {
            return Err("external meshopt buffer".into());
        }
        let src = slice(&self.bin, offset(ext)?, number(ext, "byteLength")?)?;
        let n = number(ext, "count")?;
        let stride = number(ext, "byteStride")?;
        if n.checked_mul(stride) != Some(size) || size > 256 << 20 || n == 0 {
            return Err("invalid meshopt decoded size".into());
        }
        let filter = ext["filter"].as_str().unwrap_or("NONE");
        let bytes = match (ext["mode"].as_str(), stride, filter) {
            (Some("TRIANGLES"), 2 | 4, "NONE") if n % 3 == 0 => {
                if let Some((key, bytes)) = self.index_cache.borrow().as_ref() {
                    if *key == id {
                        return Ok(View::Shared(Rc::clone(bytes)));
                    }
                }
                let mut ix = vec![0u32; n];
                decode_index_buffer(&mut ix, src)
                    .map_err(|e| format!("meshopt index decode: {e:?}"))?;
                if stride == 4 {
                    ix.into_iter().flat_map(u32::to_le_bytes).collect()
                } else {
                    let mut bytes = Vec::with_capacity(size);
                    for id in ix {
                        bytes.extend(
                            u16::try_from(id)
                                .map_err(|_| "16-bit index overflow")?
                                .to_le_bytes(),
                        );
                    }
                    bytes
                }
            }
            (Some("ATTRIBUTES"), 4, "NONE") => decoded_vertices::<4>(n, src)?,
            (Some("ATTRIBUTES"), 8, "NONE") => decoded_vertices::<8>(n, src)?,
            (Some("ATTRIBUTES"), 12, "NONE") => decoded_vertices::<12>(n, src)?,
            (Some("ATTRIBUTES"), 16, "NONE") => decoded_vertices::<16>(n, src)?,
            (Some("ATTRIBUTES"), 4, "OCTAHEDRAL") => {
                let mut data = vec![[0u8; 4]; n];
                decode_vertex_buffer(&mut data, src)
                    .map_err(|e| format!("meshopt normal decode: {e:?}"))?;
                meshopt_rs::vertex::filter::decode_filter_oct_8(&mut data);
                data.into_flattened()
            }
            _ => {
                return Err(format!(
                    "unsupported meshopt mode/stride/filter: {}/{stride}/{filter}",
                    ext["mode"]
                ))
            }
        };
        if ext["mode"] == "TRIANGLES" {
            let data = Rc::new(bytes);
            *self.index_cache.borrow_mut() = Some((id, Rc::clone(&data)));
            Ok(View::Shared(data))
        } else {
            Ok(View::Decoded(bytes))
        }
    }

    pub fn accessor(&self, id: &Value, kind: &str) -> Result<Accessor<'_>> {
        let id = id.as_u64().ok_or("missing accessor index")? as usize;
        let a = &self.root["accessors"][id];
        if a["type"] != kind || a.get("sparse").is_some() {
            return Err(format!("unsupported accessor {id} for {kind}"));
        }
        let count = number(a, "count")?;
        let component = number(a, "componentType")?;
        let width = match component {
            5120 | 5121 => 1,
            5122 | 5123 => 2,
            5125 | 5126 => 4,
            _ => return Err("unsupported component type".into()),
        };
        let dims = match kind {
            "SCALAR" => 1,
            "VEC2" => 2,
            "VEC3" => 3,
            _ => return Err("unsupported dimensions".into()),
        };
        let v = &self.root["bufferViews"][number(a, "bufferView")?];
        let stride = if v.get("byteStride").is_some() {
            number(v, "byteStride")?
        } else {
            width * dims
        };
        let start = offset(a)?;
        let end = count
            .checked_sub(1)
            .and_then(|k| k.checked_mul(stride))
            .and_then(|k| k.checked_add(start))
            .and_then(|k| k.checked_add(width * dims))
            .ok_or("invalid accessor extent")?;
        if stride < width * dims || end > number(v, "byteLength")? || count > 12_000_000 {
            return Err("invalid or oversized accessor".into());
        }
        Ok(Accessor {
            bytes: self.view(number(a, "bufferView")?)?,
            start,
            stride,
            count,
            component,
            width,
            normalized: a["normalized"] == true,
        })
    }
}

impl Accessor<'_> {
    fn at(&self, i: usize, c: usize) -> &[u8] {
        let o = self.start + self.stride * i + c * self.width;
        &self.bytes[o..o + self.width]
    }
    pub fn index(&self, i: usize) -> Result<usize> {
        let p = self.at(i, 0);
        Ok(match self.component {
            5121 => p[0] as usize,
            5123 => u16::from_le_bytes(p.try_into().unwrap()) as usize,
            5125 => u32::from_le_bytes(p.try_into().unwrap()) as usize,
            _ => return Err("invalid index type".into()),
        })
    }
    pub fn vector<const N: usize>(&self, i: usize) -> Result<[f32; N]> {
        let mut dest = [0.; N];
        for (c, val) in dest.iter_mut().enumerate() {
            let p = self.at(i, c);
            let (x, div) = match self.component {
                5120 => (p[0] as i8 as f32, 127.),
                5121 => (p[0] as f32, 255.),
                5122 => (i16::from_le_bytes(p.try_into().unwrap()) as f32, 32767.),
                5123 => (u16::from_le_bytes(p.try_into().unwrap()) as f32, 65535.),
                5126 => (f32::from_le_bytes(p.try_into().unwrap()), 1.),
                _ => return Err("invalid vertex component type".into()),
            };
            *val = if self.normalized {
                (x / div).max(-1.)
            } else {
                x
            };
            if !val.is_finite() {
                return Err("non-finite vertex attribute".into());
            }
        }
        Ok(dest)
    }
}
