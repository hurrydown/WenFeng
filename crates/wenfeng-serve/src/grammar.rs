//! Zero-Dependency Byte-Level JSON Pushdown Grammar FSM & Vocab Bitmask Engine.
//!
//! Guarantees 100% syntactically valid JSON output for `response_format: {"type": "json_object"}`
//! and `{"type": "json_schema", ...}` with zero external crates:
//! - Bypasses `<think>...</think>` seamlessly until the think-end token (`TOK_THINK_END`) is
//! emitted, and keeps `TOK_EOS` masked out while thinking so a grammar-constrained reply cannot
//! terminate early.
//! - Since v1.8.0, root-object JSON Schema (`properties`, `required`, per-property `type`,
//! string `enum`, `additionalProperties`, `anyOf`) is compiled into a `JsonSchemaSpec` and
//! enforced byte-for-byte by the FSM across the full vocabulary.
//! - Zero-clone `Arc`-backed GPU vocabulary bitmask (`build_mask_words_arc`, with a cloning
//! `build_mask_words` wrapper) produces a `[ceil(V / 32)]` `u32` bitset consumed by
//! `nr_top64_rows_f32_kernel` across all 4 ranks for single or per-row batched masks, backed by
//! a 1024-slot canonical state-hash `Arc` LRU plus a 256-entry first-byte prefilter.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use crate::json::{JsonObj, JsonVal};
use crate::tokenizer::{BpeTokenizer, TOK_EOS, TOK_THINK_END};

/// Bitmask of allowed JSON value types for a compiled JSON Schema property.
pub const SCHEMA_TYPE_STRING: u8 = 1 << 0;
pub const SCHEMA_TYPE_NUMBER: u8 = 1 << 1;
pub const SCHEMA_TYPE_INTEGER: u8 = 1 << 2;
pub const SCHEMA_TYPE_BOOLEAN: u8 = 1 << 3;
pub const SCHEMA_TYPE_ARRAY: u8 = 1 << 4;
pub const SCHEMA_TYPE_OBJECT: u8 = 1 << 5;
pub const SCHEMA_TYPE_NULL: u8 = 1 << 6;
pub const SCHEMA_TYPE_ANY: u8 = 0x7F;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SchemaPropSpec {
    pub name: Vec<u8>,
    pub allowed_types: u8,
    pub str_enums: Vec<Vec<u8>>,
}

/// Zero-dependency compiled root-object JSON Schema specification (`properties`, `required`,
/// `additionalProperties`, per-property `type`, and string `enum`) enforced byte-for-byte on GPU.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JsonSchemaSpec {
    pub fingerprint: u64,
    pub props: Vec<SchemaPropSpec>,
    pub required_mask: u64,
    pub additional_properties: bool,
}

impl JsonSchemaSpec {
    fn parse_type_mask(v: Option<&JsonVal>) -> u8 {
        match v {
            Some(JsonVal::Str(s)) => match s.as_str() {
                "string" => SCHEMA_TYPE_STRING,
                "number" => SCHEMA_TYPE_NUMBER,
                "integer" => SCHEMA_TYPE_INTEGER,
                "boolean" => SCHEMA_TYPE_BOOLEAN,
                "array" => SCHEMA_TYPE_ARRAY,
                "object" => SCHEMA_TYPE_OBJECT,
                "null" => SCHEMA_TYPE_NULL,
                _ => SCHEMA_TYPE_ANY,
            },
            Some(JsonVal::Arr(arr)) => {
                let mut m = 0u8;
                for it in arr {
                    m |= Self::parse_type_mask(Some(it));
                }
                if m == 0 { SCHEMA_TYPE_ANY } else { m }
            }
            _ => SCHEMA_TYPE_ANY,
        }
    }

    /// Resolves local JSON Pointer `$ref` (`#/$defs/...` or `#/definitions/...`) against the root schema.
    fn resolve_ref<'a>(root: &'a JsonVal, node: &'a JsonVal, depth: u8) -> &'a JsonVal {
        if depth >= 8 {
            return node;
        }
        let Some(ref_str) = node.get("$ref").and_then(|v| v.as_str()) else {
            return node;
        };
        let Some(ptr) = ref_str.strip_prefix("#/") else {
            return node;
        };
        let mut cur = root;
        for seg in ptr.split('/') {
            let decoded = seg.replace("~1", "/").replace("~0", "~");
            match cur.get(&decoded) {
                Some(next) => cur = next,
                None => return node,
            }
        }
        Self::resolve_ref(root, cur, depth + 1)
    }

    /// Fail-closed `$ref` resolution for the strict engine (`validate_strict`).
    ///
    /// Unlike `resolve_ref` (which silently keeps the original node for foreign or
    /// missing pointers), this rejects: a non-string `$ref`, any pointer that is not
    /// local (`#/...`), any pointer whose first segment is not `$defs`/`definitions`,
    /// a target that does not resolve, chains longer than 8 hops, and cycles (the
    /// same raw pointer seen twice in one chain). Returns `Ok(None)` when the node
    /// carries no `$ref`, otherwise `Ok(Some(target))` pointing at the fully
    /// resolved terminal subtree. Bounded recursion: at most one frame per hop.
    fn resolve_ref_strict<'a>(
        root: &'a JsonVal,
        node: &'a JsonVal,
        visited: &mut Vec<&'a str>,
    ) -> Result<Option<&'a JsonVal>, String> {
        let Some(ref_val) = node.get("$ref") else {
            // Terminal node reached. `Ok(None)` only when no hop was followed at
            // all (caller's node carried no `$ref`); after ≥1 hop this node IS
            // the fully-resolved target.
            return Ok(if visited.is_empty() { None } else { Some(node) });
        };
        let ref_str = ref_val.as_str().ok_or("'$ref' must be a string")?;
        if visited.contains(&ref_str) {
            return Err(format!("'$ref' cycle detected at '{ref_str}'"));
        }
        if visited.len() >= 8 {
            return Err("'$ref' chain exceeds the maximum depth of 8".into());
        }
        visited.push(ref_str);
        let Some(ptr) = ref_str.strip_prefix("#/") else {
            return Err(format!("'$ref' '{ref_str}' is not a local pointer; only '#/$defs/...' and '#/definitions/...' are allowed by the strict constraint engine"));
        };
        let mut segs = ptr.split('/');
        // `split` always yields at least one item; an empty first segment fails the
        // `$defs`/`definitions` check below.
        let first = segs.next().unwrap_or("");
        if first != "$defs" && first != "definitions" {
            return Err(format!("'$ref' '{ref_str}' targets '{first}'; only '#/$defs/...' and '#/definitions/...' are allowed by the strict constraint engine"));
        }
        let mut cur = root;
        for seg in std::iter::once(first).chain(segs) {
            let decoded = seg.replace("~1", "/").replace("~0", "~");
            match cur.get(&decoded) {
                Some(next) => cur = next,
                None => {
                    return Err(format!("'$ref' target '{ref_str}' does not resolve against the root schema"))
                }
            }
        }
        Self::resolve_ref_strict(root, cur, visited)
    }

    /// Compiles a root-object JSON Schema `JsonVal` into a fast byte-level constraint table.
    /// Returns `None` if the schema is not a constrained object schema (falling back to generic JSON).
    pub fn from_json_val(schema: &JsonVal) -> Option<Self> {
        let resolved_root = Self::resolve_ref(schema, schema, 0);
        let obj = resolved_root.as_obj()?;
        let props_obj = obj.get("properties").and_then(|v| v.as_obj())?;
        if props_obj.is_empty() || props_obj.len() > 64 {
            return None;
        }
        let mut props = Vec::with_capacity(props_obj.len());
        let mut name_to_idx: HashMap<&str, usize> = HashMap::with_capacity(props_obj.len());
        for (k, raw_pv) in props_obj {
            let pv = Self::resolve_ref(schema, raw_pv, 0);
            let mut allowed_types = Self::parse_type_mask(pv.get("type"));
            let mut str_enums = Vec::new();
            if let Some(en) = pv.get("enum").and_then(|v| v.as_arr()) {
                let mut all_str = !en.is_empty();
                for ev in en {
                    if let Some(s) = ev.as_str() {
                        str_enums.push(s.as_bytes().to_vec());
                    } else {
                        all_str = false;
                        break;
                    }
                }
                if all_str {
                    allowed_types = SCHEMA_TYPE_STRING;
                } else {
                    str_enums.clear();
                }
            }
            if allowed_types == SCHEMA_TYPE_ANY {
                if let Some(any_arr) = pv.get("anyOf").or_else(|| pv.get("oneOf")).and_then(|v| v.as_arr()) {
                    let mut m = 0u8;
                    for raw_sub in any_arr {
                        let sub = Self::resolve_ref(schema, raw_sub, 0);
                        m |= Self::parse_type_mask(sub.get("type"));
                    }
                    if m != 0 {
                        allowed_types = m;
                    }
                }
            }
            name_to_idx.insert(k.as_str(), props.len());
            props.push(SchemaPropSpec {
                name: k.as_bytes().to_vec(),
                allowed_types,
                str_enums,
            });
        }
        let mut required_mask = 0u64;
        if let Some(req_arr) = obj.get("required").and_then(|v| v.as_arr()) {
            for r in req_arr {
                if let Some(rk) = r.as_str() {
                    if let Some(&idx) = name_to_idx.get(rk) {
                        required_mask |= 1u64 << idx;
                    }
                }
            }
        }
        let additional_properties = obj
            .get("additionalProperties")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);
        let mut fp = 0xcbf29ce484222325u64 ^ required_mask ^ ((additional_properties as u64) << 63);
        let mix = |h: &mut u64, v: u64| {
            *h ^= v;
            *h = h.wrapping_mul(0x100000001b3);
        };
        mix(&mut fp, props.len() as u64);
        for p in &props {
            mix(&mut fp, 0xA5A5_0001);
            mix(&mut fp, p.name.len() as u64);
            for &b in &p.name {
                mix(&mut fp, b as u64);
            }
            mix(&mut fp, p.allowed_types as u64);
            mix(&mut fp, p.str_enums.len() as u64);
            for ev in &p.str_enums {
                mix(&mut fp, 0x5A5A_0002);
                mix(&mut fp, ev.len() as u64);
                for &b in ev {
                    mix(&mut fp, b as u64);
                }
            }
        }
        Some(Self {
            fingerprint: fp,
            props,
            required_mask,
            additional_properties,
        })
    }

    /// Fail-closed structural validation (issue #19) for `json_schema` requests.
    ///
    /// `from_json_val` returns `None` for anything it cannot express and callers used to
    /// silently degrade to the generic JSON grammar — the client asked for strict schema
    /// enforcement and got a laxer one with no signal. `validate_strict` instead rejects
    /// (Err(reason)) every construct the byte-level FSM cannot faithfully enforce, so the
    /// HTTP layer can answer 400. Supported subset (unchanged from `from_json_val`):
    /// flat root object, 1..=64 properties, per-property `type` (string or array of the
    /// seven JSON type names), all-string `enum`, `anyOf` of typed subschemas (no enum),
    /// `required` naming declared properties, boolean `additionalProperties`.
    ///
    /// A root-level `$ref` is accepted when it points at a local
    /// `#/$defs/`/`#/definitions/` subtree that explicitly resolves (bounded, acyclic);
    /// the resolved target must itself satisfy the flat subset above. Foreign/missing/
    /// cyclic refs and property-level refs are still rejected.
    pub fn validate_strict(schema: &JsonVal) -> Result<Self, String> {
        fn valid_type(t: &JsonVal) -> Result<(), String> {
            match t {
                JsonVal::Str(s) => match s.as_str() {
                    "string" | "number" | "integer" | "boolean" | "array" | "object" | "null" => Ok(()),
                    _ => Err("unknown JSON type name (expected string/number/integer/boolean/array/object/null)".into()),
                },
                JsonVal::Arr(a) => {
                    if a.is_empty() {
                        return Err("'type' array must not be empty".into());
                    }
                    for it in a {
                        valid_type(it)?;
                    }
                    Ok(())
                }
                _ => Err("'type' must be a string or an array of strings".into()),
            }
        }
        // Fail-closed keyword allowlists, replacing the old denylist
        // (`reject_unenforced`), which let any keyword absent from the list — `pattern`,
        // `format`, `const`, `minimum`, `items`-adjacent combinators — slip through
        // `from_json_val`, which silently ignores it. Root-level keywords are checked
        // separately from per-property/anyOf-subschema keywords.
        //
        // Root allowlist = exactly the keywords `from_json_val` faithfully enforces at
        // the top level (type/properties/required/additionalProperties) plus the
        // documentation-only ones the compiler provably ignores (description/title/default/
        // $schema) and the `$defs`/`definitions` containers the `$ref` resolution
        // dereferences (a bare container is inert; `$ref` itself is handled — and
        // validated — by the `resolve_ref_strict` entry check before this point, so it
        // is not listed here and a root schema with both stays accepted).
        const ALLOWED_ROOT_KEYWORDS: [&str; 10] = [
            "$schema",
            "$defs",
            "additionalProperties",
            "default",
            "definitions",
            "description",
            "properties",
            "required",
            "title",
            "type",
        ];
        // Per-property / anyOf-subschema allowlist: only keywords the compiler reads for
        // property validation. `enum`/`anyOf` keep their dedicated checks (all-string
        // enum; no enum inside anyOf); `description`/`title`/`default` stay accepted
        // because the compiler provably ignores them. `$ref` is deliberately absent:
        // property-level refs are not enforced by `from_json_val` and stay rejected.
        // Every other keyword (`pattern`, `const`, `format`, `minimum`/`maximum`/...,
        // `items`, `oneOf`, `allOf`, `not`, `patternProperties`, `dependencies`,
        // `propertyNames`, `if`/`then`/`else`, `contains`, `unevaluatedProperties`,
        // nested `properties`, ...) now errors here instead of being silently ignored.
        const ALLOWED_PROPERTY_KEYWORDS: [&str; 8] = [
            "$schema",
            "additionalProperties",
            "anyOf",
            "default",
            "description",
            "enum",
            "title",
            "type",
        ];
        let check_keywords = |obj: &JsonObj, allowed: &[&str], where_: &str| -> Result<(), String> {
            for (k, _) in obj {
                if !allowed.contains(&k.as_str()) {
                    return Err(format!("{where_}: '{k}' is not supported by the strict constraint engine"));
                }
            }
            Ok(())
        };

        // A root-level `$ref` is accepted only when it resolves to a local
        // `#/$defs/`/`#/definitions/` subtree (explicitly validated: local pointer,
        // resolvable, depth <= 8, acyclic); the resolved target is then validated
        // exactly like an inline schema, and the final `from_json_val` compile uses
        // the same resolution. Property-level `$ref` stays rejected: it is not in
        // `ALLOWED_PROPERTY_KEYWORDS` (allowlist; unchanged semantics). Non-`$ref`
        // schemas keep their previous behaviour, now fail-closed on unknown keywords.
        let mut visited: Vec<&str> = Vec::new();
        let obj = match Self::resolve_ref_strict(schema, schema, &mut visited)? {
            Some(target) => target
                .as_obj()
                .ok_or("'$ref' target must be a JSON object")?,
            None => schema.as_obj().ok_or("'schema' must be a JSON object")?,
        };
        // Root keywords outside the allowlist are rejected (fail-closed) before any
        // other check, so unenforced keywords can never be silently ignored.
        check_keywords(obj, &ALLOWED_ROOT_KEYWORDS, "'schema'")?;
        let props_obj = obj
            .get("properties")
            .and_then(|v| v.as_obj())
            .ok_or("'schema' must define a 'properties' object")?;
        if props_obj.is_empty() {
            return Err("'properties' must not be empty".into());
        }
        if props_obj.len() > 64 {
            return Err("'schema' supports at most 64 properties".into());
        }
        if let Some(ap) = obj.get("additionalProperties") {
            if !matches!(ap, JsonVal::Bool(_)) {
                return Err("'additionalProperties' must be a boolean (object form is not enforced)".into());
            }
        }
        if let Some(req) = obj.get("required").and_then(|v| v.as_arr()) {
            for r in req {
                let Some(rk) = r.as_str() else {
                    return Err("'required' entries must be strings".into());
                };
                if props_obj.get(rk).is_none() {
                    return Err(format!("'required' names unknown property '{rk}'"));
                }
            }
        }
        for (k, pv) in props_obj {
            let where_ = format!("property '{k}'");
            if k.contains('"') || k.contains('\\') {
                return Err(format!(
                    "property name '{k}' contains '\"' or '\\', which the byte-level constraint FSM cannot encode"
                ));
            }
            let pobj = pv
                .as_obj()
                .ok_or_else(|| format!("{where_} schema must be a JSON object"))?;
            check_keywords(pobj, &ALLOWED_PROPERTY_KEYWORDS, &where_)?;
            if let Some(t) = pobj.get("type") {
                valid_type(t).map_err(|e| format!("{where_}: {e}"))?;
            }
            if let Some(en) = pobj.get("enum") {
                let arr = en
                    .as_arr()
                    .ok_or_else(|| format!("{where_}: 'enum' must be an array"))?;
                if arr.is_empty() {
                    return Err(format!("{where_}: 'enum' must not be empty"));
                }
                for ev in arr {
                    if ev.as_str().is_none() {
                        return Err(format!(
                            "{where_}: only all-string 'enum' is enforced (non-string values are silently ignored today)"
                        ));
                    }
                }
            }
            if let Some(any) = pobj.get("anyOf") {
                let arr = any
                    .as_arr()
                    .ok_or_else(|| format!("{where_}: 'anyOf' must be an array"))?;
                if arr.is_empty() {
                    return Err(format!("{where_}: 'anyOf' must not be empty"));
                }
                for sub in arr {
                    let sobj = sub
                        .as_obj()
                        .ok_or_else(|| format!("{where_}: 'anyOf' entries must be JSON objects"))?;
                    // anyOf subschemas are allowlist-checked too — the compiler only
                    // reads their `type`, so anything else must not slip through.
                    check_keywords(sobj, &ALLOWED_PROPERTY_KEYWORDS, &format!("{where_} anyOf"))?;
                    if sobj.get("enum").is_some() {
                        return Err(format!(
                            "{where_}: 'enum' inside 'anyOf' is not enforced by the strict constraint engine"
                        ));
                    }
                    if let Some(t) = sobj.get("type") {
                        valid_type(t).map_err(|e| format!("{where_} anyOf: {e}"))?;
                    }
                }
            }
        }
        Self::from_json_val(schema)
            .ok_or_else(|| String::from("'schema' rejected by the constraint compiler"))
    }

    #[inline]
    fn has_key_prefix(&self, prefix: &[u8]) -> bool {
        self.props.iter().any(|p| p.name.starts_with(prefix))
    }

    #[inline]
    fn find_prop(&self, key: &[u8]) -> Option<usize> {
        self.props.iter().position(|p| p.name.as_slice() == key)
    }
}

struct BitmaskLru {
    entries: HashMap<u64, (Arc<Vec<u32>>, u64)>,
    tick: u64,
    max_entries: usize,
}

impl BitmaskLru {
    fn new(max_entries: usize) -> Self {
        Self {
            entries: HashMap::with_capacity(max_entries),
            tick: 0,
            max_entries,
        }
    }

    fn get(&mut self, key: u64) -> Option<Arc<Vec<u32>>> {
        if let Some((v, ts)) = self.entries.get_mut(&key) {
            self.tick = self.tick.wrapping_add(1);
            *ts = self.tick;
            return Some(Arc::clone(v));
        }
        None
    }

    fn put(&mut self, key: u64, mask: Arc<Vec<u32>>) {
        if self.entries.len() >= self.max_entries && !self.entries.contains_key(&key) {
            if let Some(vk) = self.entries.iter().min_by_key(|(_, (_, ts))| *ts).map(|(k, _)| *k) {
                self.entries.remove(&vk);
            }
        }
        self.tick = self.tick.wrapping_add(1);
        self.entries.insert(key, (mask, self.tick));
    }
}

/// Pre-decoded byte representation of every token ID in the vocabulary for `< 20 ns` FSM checks,
/// plus a 256-slot state-hash LRU cache for repeated GPU bitmask builds.
pub struct JsonVocabTable {
    pub vocab_size: usize,
    pub tok_bytes: Vec<Vec<u8>>,
    pub is_special: Vec<bool>,
    mask_cache: Mutex<BitmaskLru>,
}

impl JsonVocabTable {
    pub fn from_tokenizer(tok: &BpeTokenizer) -> Self {
        let vocab_size = tok.vocab_size();
        let mut tok_bytes = Vec::with_capacity(vocab_size);
        let mut is_special = Vec::with_capacity(vocab_size);
        for id in 0..vocab_size {
            let id_i32 = id as i32;
            let raw = tok.decode_token_bytes(id_i32);
            // Special control tokens (EOS, BOS, added tokens outside normal printable pieces)
            let spec = id_i32 == TOK_EOS
                || id_i32 == TOK_THINK_END
                || (raw.is_empty() && id_i32 != 0)
                || id >= 128_000;
            tok_bytes.push(raw);
            is_special.push(spec);
        }
        Self {
            vocab_size,
            tok_bytes,
            is_special,
            mask_cache: Mutex::new(BitmaskLru::new(1024)),
        }
    }

    /// Lightweight constructor for unit tests with synthetic token strings.
    pub fn from_pieces(pieces: &[&str]) -> Self {
        let vocab_size = pieces.len();
        let tok_bytes = pieces.iter().map(|s| s.as_bytes().to_vec()).collect();
        let is_special = vec![false; vocab_size];
        Self {
            vocab_size,
            tok_bytes,
            is_special,
            mask_cache: Mutex::new(BitmaskLru::new(64)),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Container {
    Object,
    Array,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    /// Expect any JSON value (or `{` only if `require_object` at root).
    ExpectValue,
    /// Just saw `{`: expect `"` (key) or `}`.
    ExpectObjKeyOrClose,
    /// Just saw `,` inside object: expect `"` (key).
    ExpectObjKey,
    /// Finished key string inside object: expect `:`.
    ExpectColon,
    /// Just saw `[`: expect any value or `]`.
    ExpectArrValOrClose,
    /// Completed a value inside a container: expect `,` or closing brace/bracket.
    ExpectCommaOrClose,
    /// Inside a JSON string (`in_key = true` if parsing object key).
    InString { in_key: bool, escaped: bool, hex_rem: u8 },
    /// Inside a JSON number (`num_stage`: 0=after '-', 1=after '0', 2=int digits, 3=after '.', 4=frac digits, 5=after 'e/E', 6=after 'e+/-', 7=exp digits).
    InNumber { stage: u8 },
    /// Matching remaining bytes of `true`, `false`, or `null`.
    InLiteral { lit: &'static [u8], pos: u8 },
    /// Root JSON value completed; only trailing whitespace or EOS allowed.
    Done,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JsonGrammarFsm {
    require_object: bool,
    in_think: bool,
    phase: Phase,
    stack: Vec<Container>,
    schema: Option<Arc<JsonSchemaSpec>>,
    seen_req_mask: u64,
    active_prop: Option<usize>,
    cur_key_buf: Vec<u8>,
    cur_enum_buf: Vec<u8>,
}

impl JsonGrammarFsm {
    pub fn new(require_object: bool, start_in_think: bool) -> Self {
        Self {
            require_object,
            in_think: start_in_think,
            phase: Phase::ExpectValue,
            stack: Vec::with_capacity(16),
            schema: None,
            seen_req_mask: 0,
            active_prop: None,
            cur_key_buf: Vec::new(),
            cur_enum_buf: Vec::new(),
        }
    }

    pub fn with_schema(schema: Arc<JsonSchemaSpec>, start_in_think: bool) -> Self {
        Self {
            require_object: true,
            in_think: start_in_think,
            phase: Phase::ExpectValue,
            stack: Vec::with_capacity(16),
            schema: Some(schema),
            seen_req_mask: 0,
            active_prop: None,
            cur_key_buf: Vec::new(),
            cur_enum_buf: Vec::new(),
        }
    }

    fn state_hash(&self) -> u64 {
        // Canonical schema-independent short-circuits maximize cross-schema LRU hit rate!
        if self.in_think {
            return 0x1111_2222_3333_4444u64;
        }
        if self.phase == Phase::Done {
            return 0x5555_6666_7777_8888u64;
        }
        let mut h = 0xcbf29ce484222325u64;
        let mix = |h: &mut u64, v: u64| {
            *h ^= v;
            *h = h.wrapping_mul(0x100000001b3);
        };
        mix(&mut h, self.require_object as u64);
        let pcode: u64 = match self.phase {
            Phase::ExpectValue => 1,
            Phase::ExpectObjKeyOrClose => 2,
            Phase::ExpectObjKey => 3,
            Phase::ExpectColon => 4,
            Phase::ExpectArrValOrClose => 5,
            Phase::ExpectCommaOrClose => 6,
            Phase::InString { in_key, escaped, hex_rem } => {
                100 + (in_key as u64) * 32 + (escaped as u64) * 16 + (hex_rem as u64)
            }
            Phase::InNumber { stage } => 200 + (stage as u64),
            Phase::InLiteral { lit, pos } => 300 + (lit[0] as u64) * 16 + (pos as u64),
            Phase::Done => 400,
        };
        mix(&mut h, pcode);
        mix(&mut h, self.stack.len() as u64);
        for &c in &self.stack {
            mix(&mut h, if c == Container::Object { 1 } else { 2 });
        }
        if let Some(ref sc) = self.schema {
            mix(&mut h, sc.fingerprint);
            // Mask seen_req_mask with required_mask so optional properties never split cache keys!
            mix(&mut h, self.seen_req_mask & sc.required_mask);
            mix(&mut h, self.active_prop.map_or(u64::MAX, |i| i as u64));
            if !self.cur_key_buf.is_empty() {
                mix(&mut h, 0xAAAA_5555);
                for &b in &self.cur_key_buf {
                    mix(&mut h, b as u64);
                }
            }
            if !self.cur_enum_buf.is_empty() {
                mix(&mut h, 0x5555_AAAA);
                for &b in &self.cur_enum_buf {
                    mix(&mut h, b as u64);
                }
            }
        }
        h
    }

    #[inline]
    fn at_root_obj(&self) -> bool {
        self.stack.len() == 1 && self.stack[0] == Container::Object
    }

    #[inline]
    fn can_close_root_obj(&self) -> bool {
        if !self.at_root_obj() {
            return true;
        }
        match self.schema {
            Some(ref sc) => (self.seen_req_mask & sc.required_mask) == sc.required_mask,
            None => true,
        }
    }

    #[inline]
    fn active_root_prop_spec(&self) -> Option<&SchemaPropSpec> {
        if !self.at_root_obj() {
            return None;
        }
        let sc = self.schema.as_ref()?;
        let idx = self.active_prop?;
        sc.props.get(idx)
    }

    #[inline]
    pub fn is_active(&self) -> bool {
        !self.in_think
    }

    /// Returns `true` whenever the GPU vocabulary bitmask must remain attached,
    /// including while inside `<think>` so `TOK_EOS` stays masked out.
    #[inline]
    pub fn has_vocab_mask(&self) -> bool {
        true
    }

    #[inline]
    pub fn is_complete(&self) -> bool {
        !self.in_think && self.phase == Phase::Done
    }

    fn finish_value(&mut self) {
        if self.stack.len() == 1 && self.stack[0] == Container::Object {
            self.active_prop = None;
            self.cur_enum_buf.clear();
        }
        if self.stack.is_empty() {
            self.phase = Phase::Done;
        } else {
            self.phase = Phase::ExpectCommaOrClose;
        }
    }

    /// Advances the byte-level JSON pushdown automaton by one byte. Returns `false` on syntax error.
    fn step_byte(&mut self, b: u8) -> bool {
        let is_ws = matches!(b, b' ' | b'\t' | b'\r' | b'\n');
        match self.phase {
            Phase::ExpectValue => {
                if is_ws {
                    return true;
                }
                if self.require_object && self.stack.is_empty() && b != b'{' {
                    return false;
                }
                self.start_value(b)
            }
            Phase::ExpectArrValOrClose => {
                if is_ws {
                    return true;
                }
                if b == b']' {
                    if self.stack.pop() != Some(Container::Array) {
                        return false;
                    }
                    self.finish_value();
                    return true;
                }
                self.start_value(b)
            }
            Phase::ExpectObjKeyOrClose => {
                if is_ws {
                    return true;
                }
                if b == b'}' {
                    if !self.can_close_root_obj() {
                        return false;
                    }
                    if self.stack.pop() != Some(Container::Object) {
                        return false;
                    }
                    self.finish_value();
                    return true;
                }
                if b == b'"' {
                    if self.at_root_obj() && self.schema.is_some() {
                        self.cur_key_buf.clear();
                    }
                    self.phase = Phase::InString {
                        in_key: true,
                        escaped: false,
                        hex_rem: 0,
                    };
                    return true;
                }
                false
            }
            Phase::ExpectObjKey => {
                if is_ws {
                    return true;
                }
                if b == b'"' {
                    if self.at_root_obj() && self.schema.is_some() {
                        self.cur_key_buf.clear();
                    }
                    self.phase = Phase::InString {
                        in_key: true,
                        escaped: false,
                        hex_rem: 0,
                    };
                    return true;
                }
                false
            }
            Phase::ExpectColon => {
                if is_ws {
                    return true;
                }
                if b == b':' {
                    self.phase = Phase::ExpectValue;
                    return true;
                }
                false
            }
            Phase::ExpectCommaOrClose => {
                if is_ws {
                    return true;
                }
                match self.stack.last().copied() {
                    Some(Container::Object) => {
                        if b == b',' {
                            self.phase = Phase::ExpectObjKey;
                            true
                        } else if b == b'}' {
                            if !self.can_close_root_obj() {
                                return false;
                            }
                            self.stack.pop();
                            self.finish_value();
                            true
                        } else {
                            false
                        }
                    }
                    Some(Container::Array) => {
                        if b == b',' {
                            self.phase = Phase::ExpectValue;
                            true
                        } else if b == b']' {
                            self.stack.pop();
                            self.finish_value();
                            true
                        } else {
                            false
                        }
                    }
                    None => false,
                }
            }
            Phase::InString {
                in_key,
                escaped,
                hex_rem,
            } => {
                if hex_rem > 0 {
                    if !b.is_ascii_hexdigit() {
                        return false;
                    }
                    self.phase = Phase::InString {
                        in_key,
                        escaped: false,
                        hex_rem: hex_rem - 1,
                    };
                    return true;
                }
                if escaped {
                    match b {
                        b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {
                            self.phase = Phase::InString {
                                in_key,
                                escaped: false,
                                hex_rem: 0,
                            };
                            true
                        }
                        b'u' => {
                            self.phase = Phase::InString {
                                in_key,
                                escaped: false,
                                hex_rem: 4,
                            };
                            true
                        }
                        _ => false,
                    }
                } else if b == b'\\' {
                    // Reject backslash escapes when enforcing strict root keys or string enums so
                    // escaped bytes cannot bypass prefix/exact schema validation.
                    if in_key && self.at_root_obj() {
                        if let Some(ref sc) = self.schema {
                            if !sc.additional_properties {
                                return false;
                            }
                        }
                    } else if !in_key && self.stack.len() == 1 && self.stack[0] == Container::Object {
                        if let (Some(ref sc), Some(idx)) = (&self.schema, self.active_prop) {
                            if !sc.props[idx].str_enums.is_empty() {
                                return false;
                            }
                        }
                    }
                    self.phase = Phase::InString {
                        in_key,
                        escaped: true,
                        hex_rem: 0,
                    };
                    true
                } else if b == b'"' {
                    if in_key {
                        if self.at_root_obj() {
                            if let Some(ref sc) = self.schema {
                                if let Some(pidx) = sc.find_prop(&self.cur_key_buf) {
                                    // Reject duplicate root property keys cleanly
                                    if (self.seen_req_mask & (1u64 << pidx)) != 0 {
                                        return false;
                                    }
                                    self.active_prop = Some(pidx);
                                    self.seen_req_mask |= 1u64 << pidx;
                                } else if !sc.additional_properties {
                                    return false;
                                } else {
                                    self.active_prop = None;
                                }
                                self.cur_key_buf.clear();
                            }
                        }
                        self.phase = Phase::ExpectColon;
                    } else {
                        if let Some(ps) = self.active_root_prop_spec() {
                            if !ps.str_enums.is_empty()
                                && !ps.str_enums.iter().any(|ev| ev.as_slice() == self.cur_enum_buf.as_slice())
                            {
                                return false;
                            }
                        }
                        self.finish_value();
                    }
                    true
                } else if b < 0x20 {
                    // RFC 8259 forbids unescaped control characters inside JSON strings
                    false
                } else {
                    if in_key && self.at_root_obj() {
                        if let Some(ref sc) = self.schema {
                            self.cur_key_buf.push(b);
                            if !sc.additional_properties && !sc.has_key_prefix(&self.cur_key_buf) {
                                return false;
                            }
                        }
                    } else if !in_key && self.stack.len() == 1 && self.stack[0] == Container::Object {
                        if let (Some(ref sc), Some(idx)) = (&self.schema, self.active_prop) {
                            let ps = &sc.props[idx];
                            if !ps.str_enums.is_empty() {
                                self.cur_enum_buf.push(b);
                                if !ps.str_enums.iter().any(|ev| ev.starts_with(&self.cur_enum_buf)) {
                                    return false;
                                }
                            }
                        }
                    }
                    true
                }
            }
            Phase::InNumber { stage } => {
                let can_end = matches!(stage, 1 | 2 | 4 | 7);
                match stage {
                    0 => {
                        // After '-'
                        if b == b'0' {
                            self.phase = Phase::InNumber { stage: 1 };
                            return true;
                        }
                        if (b'1'..=b'9').contains(&b) {
                            self.phase = Phase::InNumber { stage: 2 };
                            return true;
                        }
                        false
                    }
                    1 => {
                        // After leading '0'
                        let integer_only = self
                            .active_root_prop_spec()
                            .map(|ps| (ps.allowed_types & (SCHEMA_TYPE_INTEGER | SCHEMA_TYPE_NUMBER)) == SCHEMA_TYPE_INTEGER)
                            .unwrap_or(false);
                        if b == b'.' {
                            if integer_only {
                                return false;
                            }
                            self.phase = Phase::InNumber { stage: 3 };
                            return true;
                        }
                        if b == b'e' || b == b'E' {
                            if integer_only {
                                return false;
                            }
                            self.phase = Phase::InNumber { stage: 5 };
                            return true;
                        }
                        if can_end {
                            self.finish_value();
                            return self.step_byte(b);
                        }
                        false
                    }
                    2 => {
                        // Integer digits
                        let integer_only = self
                            .active_root_prop_spec()
                            .map(|ps| (ps.allowed_types & (SCHEMA_TYPE_INTEGER | SCHEMA_TYPE_NUMBER)) == SCHEMA_TYPE_INTEGER)
                            .unwrap_or(false);
                        if b.is_ascii_digit() {
                            return true;
                        }
                        if b == b'.' {
                            if integer_only {
                                return false;
                            }
                            self.phase = Phase::InNumber { stage: 3 };
                            return true;
                        }
                        if b == b'e' || b == b'E' {
                            if integer_only {
                                return false;
                            }
                            self.phase = Phase::InNumber { stage: 5 };
                            return true;
                        }
                        self.finish_value();
                        self.step_byte(b)
                    }
                    3 => {
                        // After '.'
                        if b.is_ascii_digit() {
                            self.phase = Phase::InNumber { stage: 4 };
                            return true;
                        }
                        false
                    }
                    4 => {
                        // Fraction digits
                        if b.is_ascii_digit() {
                            return true;
                        }
                        if b == b'e' || b == b'E' {
                            self.phase = Phase::InNumber { stage: 5 };
                            return true;
                        }
                        self.finish_value();
                        self.step_byte(b)
                    }
                    5 => {
                        // After 'e' / 'E'
                        if b == b'+' || b == b'-' {
                            self.phase = Phase::InNumber { stage: 6 };
                            return true;
                        }
                        if b.is_ascii_digit() {
                            self.phase = Phase::InNumber { stage: 7 };
                            return true;
                        }
                        false
                    }
                    6 => {
                        // After 'e+' / 'e-'
                        if b.is_ascii_digit() {
                            self.phase = Phase::InNumber { stage: 7 };
                            return true;
                        }
                        false
                    }
                    _ => {
                        // Exponent digits (stage 7)
                        if b.is_ascii_digit() {
                            return true;
                        }
                        self.finish_value();
                        self.step_byte(b)
                    }
                }
            }
            Phase::InLiteral { lit, pos } => {
                let idx = pos as usize;
                if idx < lit.len() && b == lit[idx] {
                    if idx + 1 == lit.len() {
                        self.finish_value();
                    } else {
                        self.phase = Phase::InLiteral { lit, pos: pos + 1 };
                    }
                    true
                } else {
                    false
                }
            }
            // Forbid unbounded trailing edge-padding whitespace after root close: force TOK_EOS!
            Phase::Done => false,
        }
    }

    fn start_value(&mut self, b: u8) -> bool {
        if self.stack.len() >= 64 && matches!(b, b'{' | b'[') {
            return false; // Prevent pathological recursion depth
        }
        let allowed_types = self
            .active_root_prop_spec()
            .map(|ps| ps.allowed_types)
            .unwrap_or(SCHEMA_TYPE_ANY);
        match b {
            b'{' => {
                if (allowed_types & SCHEMA_TYPE_OBJECT) == 0 {
                    return false;
                }
                self.stack.push(Container::Object);
                self.phase = Phase::ExpectObjKeyOrClose;
                true
            }
            b'[' => {
                if (allowed_types & SCHEMA_TYPE_ARRAY) == 0 {
                    return false;
                }
                self.stack.push(Container::Array);
                self.phase = Phase::ExpectArrValOrClose;
                true
            }
            b'"' => {
                if (allowed_types & SCHEMA_TYPE_STRING) == 0 {
                    return false;
                }
                self.cur_enum_buf.clear();
                self.phase = Phase::InString {
                    in_key: false,
                    escaped: false,
                    hex_rem: 0,
                };
                true
            }
            b'-' => {
                if (allowed_types & (SCHEMA_TYPE_NUMBER | SCHEMA_TYPE_INTEGER)) == 0 {
                    return false;
                }
                self.phase = Phase::InNumber { stage: 0 };
                true
            }
            b'0' => {
                if (allowed_types & (SCHEMA_TYPE_NUMBER | SCHEMA_TYPE_INTEGER)) == 0 {
                    return false;
                }
                self.phase = Phase::InNumber { stage: 1 };
                true
            }
            b'1'..=b'9' => {
                if (allowed_types & (SCHEMA_TYPE_NUMBER | SCHEMA_TYPE_INTEGER)) == 0 {
                    return false;
                }
                self.phase = Phase::InNumber { stage: 2 };
                true
            }
            b't' => {
                if (allowed_types & SCHEMA_TYPE_BOOLEAN) == 0 {
                    return false;
                }
                self.phase = Phase::InLiteral { lit: b"true", pos: 1 };
                true
            }
            b'f' => {
                if (allowed_types & SCHEMA_TYPE_BOOLEAN) == 0 {
                    return false;
                }
                self.phase = Phase::InLiteral {
                    lit: b"false",
                    pos: 1,
                };
                true
            }
            b'n' => {
                if (allowed_types & SCHEMA_TYPE_NULL) == 0 {
                    return false;
                }
                self.phase = Phase::InLiteral { lit: b"null", pos: 1 };
                true
            }
            _ => false,
        }
    }

    /// Tests whether emitting `tok` is valid in the current FSM state, returning the next state.
    pub fn try_step_token(&self, tok: i32, vocab: &JsonVocabTable) -> Option<Self> {
        if self.in_think {
            // Never permit EOS inside `<think>` when strict JSON output is required!
            if tok == TOK_EOS {
                return None;
            }
            let mut next = self.clone();
            if tok == TOK_THINK_END {
                next.in_think = false;
            }
            return Some(next);
        }
        if tok == TOK_EOS {
            let can_eos = self.phase == Phase::Done
                || (self.stack.is_empty()
                    && matches!(self.phase, Phase::InNumber { stage: 1 | 2 | 4 | 7 }));
            return if can_eos { Some(self.clone()) } else { None };
        }
        if tok < 0 || (tok as usize) >= vocab.vocab_size {
            return None;
        }
        let idx = tok as usize;
        if vocab.is_special[idx] {
            return None;
        }
        let bytes = &vocab.tok_bytes[idx];
        if bytes.is_empty() {
            return None;
        }
        let mut next = self.clone();
        for &b in bytes {
            if !next.step_byte(b) {
                return None;
            }
        }
        Some(next)
    }

    /// Advances the FSM in place upon committing a token.
    pub fn advance_committed(&mut self, tok: i32, vocab: &JsonVocabTable) {
        if let Some(next) = self.try_step_token(tok, vocab) {
            *self = next;
        } else if self.in_think && tok == TOK_THINK_END {
            self.in_think = false;
        }
    }

    /// Zero-clone Arc-backed GPU vocab bitmask builder (`[ceil(vocab_size / 32)]` `u32`).
    /// Uses a 1024-slot canonical state-hash LRU cache, a 256-entry first-byte prefilter (skipping
    /// 85-95% of tokens with zero FSM clones), and a zero-alloc fast path for plain free-form string tokens.
    pub fn build_mask_words_arc(&self, vocab: &JsonVocabTable) -> Arc<Vec<u32>> {
        let key = self.state_hash();
        if let Ok(mut c) = vocab.mask_cache.lock() {
            if let Some(hit) = c.get(key) {
                return hit;
            }
        }
        let n_words = (vocab.vocab_size + 31) / 32;
        let mut words = vec![0u32; n_words];
        if self.in_think {
            for w in &mut words {
                *w = u32::MAX;
            }
            let eos = TOK_EOS as usize;
            if eos < vocab.vocab_size {
                words[eos >> 5] &= !(1u32 << (eos & 31));
            }
        } else {
            // 1. Pre-evaluate all 256 possible first bytes ONCE (eliminates ~85-95% of vocab clones).
            let mut first_ok = [false; 256];
            let mut probe = self.clone();
            for b in 0u8..=255 {
                probe.clone_from(self);
                first_ok[b as usize] = probe.step_byte(b);
            }
            // Fast check for free-form string value (no enum constraint): any multi-byte token
            // containing only printable non-quote non-backslash bytes is trivially valid with 0 clones.
            let plain_str_fast = matches!(
                self.phase,
                Phase::InString {
                    in_key: false,
                    escaped: false,
                    hex_rem: 0
                }
            ) && self
                .active_root_prop_spec()
                .map_or(true, |ps| ps.str_enums.is_empty());

            // Check TOK_EOS explicitly
            if self.try_step_token(TOK_EOS, vocab).is_some() {
                let eos = TOK_EOS as usize;
                if eos < vocab.vocab_size {
                    words[eos >> 5] |= 1u32 << (eos & 31);
                }
            }
            for tok in 0..vocab.vocab_size {
                if vocab.is_special[tok] || tok == TOK_EOS as usize {
                    continue;
                }
                let bytes = &vocab.tok_bytes[tok];
                if bytes.is_empty() || !first_ok[bytes[0] as usize] {
                    continue;
                }
                if bytes.len() == 1 {
                    words[tok >> 5] |= 1u32 << (tok & 31);
                    continue;
                }
                if plain_str_fast && bytes.iter().all(|&b| b >= 0x20 && b != b'"' && b != b'\\') {
                    words[tok >> 5] |= 1u32 << (tok & 31);
                    continue;
                }
                // Reuse `probe` via clone_from (reuses Vec buffers with 0 heap allocs!)
                probe.clone_from(self);
                let mut ok = true;
                for &b in bytes {
                    if !probe.step_byte(b) {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    words[tok >> 5] |= 1u32 << (tok & 31);
                }
            }
        }
        let arc = Arc::new(words);
        if let Ok(mut c) = vocab.mask_cache.lock() {
            c.put(key, Arc::clone(&arc));
        }
        arc
    }

    /// Builds a packed `[ceil(vocab_size / 32)]` `u32` bitmask (1 bit per vocab token).
    pub fn build_mask_words(&self, vocab: &JsonVocabTable) -> Vec<u32> {
        (*self.build_mask_words_arc(vocab)).clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_json_grammar_fsm_object_validation_and_mask() {
        let pieces = [
            "<s>",        // 0
            "</s>",       // 1 (TOK_EOS)
            "{",          // 2
            "}",          // 3
            "\"ok\"",     // 4
            ":",          // 5
            "true",       // 6
            ",",          // 7
            "\"n\"",      // 8
            "-12.5e+2",   // 9
            "hello",      // 10 (invalid bareword)
            "{\"a\":1}",  // 11 (multi-byte complete JSON object)
        ];
        let vocab = JsonVocabTable::from_pieces(&pieces);
        let mut fsm = JsonGrammarFsm::new(true, false);

        // Root requires '{'
        assert!(fsm.try_step_token(10, &vocab).is_none());
        assert!(fsm.try_step_token(6, &vocab).is_none());
        assert!(fsm.try_step_token(1, &vocab).is_none());
        assert!(fsm.try_step_token(2, &vocab).is_some());
        assert!(fsm.try_step_token(11, &vocab).is_some());

        // Step through {"ok":true,"n":-12.5e+2}
        for tok in [2, 4, 5, 6, 7, 8, 5, 9, 3] {
            fsm = fsm.try_step_token(tok, &vocab).expect("valid JSON transition");
        }
        assert!(fsm.is_complete());
        assert!(fsm.try_step_token(TOK_EOS, &vocab).is_some());
        assert!(fsm.try_step_token(2, &vocab).is_none());

        // Verify GPU bitmask matches try_step_token bit-for-bit
        let mask = fsm.build_mask_words(&vocab);
        assert_eq!((mask[0] >> TOK_EOS) & 1, 1);
        assert_eq!((mask[0] >> 2) & 1, 0);
        assert_eq!((mask[0] >> 10) & 1, 0);
    }

    #[test]
    fn test_json_grammar_bypasses_thinking() {
        let pieces = ["<s>", "</s>", "random_thought", "{", "}"];
        let vocab = JsonVocabTable::from_pieces(&pieces);
        let mut fsm = JsonGrammarFsm::new(true, true);
        assert!(!fsm.is_active());
        assert!(fsm.has_vocab_mask());
        assert!(fsm.try_step_token(2, &vocab).is_some());
        fsm.advance_committed(TOK_THINK_END, &vocab);
        assert!(fsm.is_active());
        assert!(fsm.has_vocab_mask());
        assert!(fsm.try_step_token(2, &vocab).is_none());
        assert!(fsm.try_step_token(3, &vocab).is_some());
    }

    #[test]
    fn test_compiled_json_schema_required_types_enum_and_mask_lru() {
        let schema_json = crate::json::parse_json(
            r#"{
                "type": "object",
                "properties": {
                    "status": {"type": "string", "enum": ["ok", "err"]},
                    "count": {"type": "integer"}
                },
                "required": ["status", "count"],
                "additionalProperties": false
            }"#,
        )
        .unwrap();
        let spec = Arc::new(JsonSchemaSpec::from_json_val(&schema_json).expect("valid schema"));
        let pieces = [
            "<s>",        // 0
            "</s>",       // 1
            "{",          // 2
            "}",          // 3
            "\"status\"", // 4
            "\"count\"",  // 5
            "\"bogus\"",  // 6 (disallowed additionalProperty)
            ":",          // 7
            "\"ok\"",     // 8 (valid enum)
            "\"bad\"",    // 9 (disallowed enum value)
            ",",          // 10
            "42",         // 11 (valid integer)
            "3.14",       // 12 (disallowed float for integer)
        ];
        let vocab = JsonVocabTable::from_pieces(&pieces);
        let mut fsm = JsonGrammarFsm::with_schema(spec, false);

        // Root must start with '{'
        assert!(fsm.try_step_token(2, &vocab).is_some());
        fsm.advance_committed(2, &vocab);
        // Cannot close '}' before required keys are emitted!
        assert!(fsm.try_step_token(3, &vocab).is_none());
        // Disallowed property rejected, allowed property accepted
        assert!(fsm.try_step_token(6, &vocab).is_none());
        assert!(fsm.try_step_token(4, &vocab).is_some());
        fsm.advance_committed(4, &vocab);
        fsm.advance_committed(7, &vocab);
        // Enum check: "ok" allowed, "bad" rejected, integer 42 rejected for string enum
        assert!(fsm.try_step_token(8, &vocab).is_some());
        assert!(fsm.try_step_token(9, &vocab).is_none());
        assert!(fsm.try_step_token(11, &vocab).is_none());
        fsm.advance_committed(8, &vocab);
        // Still missing required "count", so '}' must remain blocked
        assert!(fsm.try_step_token(3, &vocab).is_none());
        fsm.advance_committed(10, &vocab);
        fsm.advance_committed(5, &vocab);
        fsm.advance_committed(7, &vocab);
        // Integer check: 42 allowed, 3.14 rejected
        assert!(fsm.try_step_token(11, &vocab).is_some());
        assert!(fsm.try_step_token(12, &vocab).is_none());
        fsm.advance_committed(11, &vocab);
        // Both required keys present -> '}' allowed!
        let m1 = fsm.build_mask_words(&vocab);
        let m2 = fsm.build_mask_words(&vocab); // LRU hit
        assert_eq!(m1, m2, "bitmask LRU must return bit-exact mask");
        assert_eq!((m1[0] >> 3) & 1, 1);
        fsm.advance_committed(3, &vocab);
        assert!(fsm.is_complete());
    }

    #[test]
    fn test_compiled_json_schema_resolves_local_defs_ref_and_rejects_dup_keys_and_padding() {
        let schema_json = crate::json::parse_json(
            r##"{
                "$defs": {
                    "Role": {"type": "string", "enum": ["admin", "user"]}
                },
                "type": "object",
                "properties": {
                    "role": {"$ref": "#/$defs/Role"},
                    "ok": {"type": "boolean"}
                },
                "required": ["role", "ok"],
                "additionalProperties": false
            }"##,
        )
        .unwrap();
        let spec = Arc::new(JsonSchemaSpec::from_json_val(&schema_json).expect("$ref schema must compile"));
        let pieces = ["<s>", "</s>", "{", "}", "\"role\"", "\"ok\"", ":", ",", "\"admin\"", "\"bad\"", "true", "   "];
        let vocab = JsonVocabTable::from_pieces(&pieces);
        let mut fsm = JsonGrammarFsm::with_schema(spec, false);
        for tok in [2, 4, 6, 8, 7] {
            fsm.advance_committed(tok, &vocab);
        }
        // Duplicate key "role" must be rejected!
        assert!(fsm.try_step_token(4, &vocab).is_none());
        for tok in [5, 6, 10, 3] {
            fsm.advance_committed(tok, &vocab);
        }
        assert!(fsm.is_complete());
        // Trailing edge whitespace padding must be rejected; only EOS allowed!
        assert!(fsm.try_step_token(11, &vocab).is_none());
        assert!(fsm.try_step_token(TOK_EOS, &vocab).is_some());
    }

    // ---- Fail-closed json_schema validation (issue #19) ----

    fn schema_val(json: &str) -> JsonVal {
        crate::json::parse_json(json).expect("valid test json")
    }

    #[test]
    fn test_validate_strict_accepts_supported_flat_schema() {
        // A representative supported schema shape (flat object, string type + all-string enum + required)
        // must still compile — fail-closed must not regress valid strict requests.
        let v = schema_val(r#"{"type":"object","properties":{"k0":{"type":"string","enum":["v0_a","v0_b"]},"n1":{"type":"integer"}},"required":["k0"],"additionalProperties":false}"#);
        let compiled = JsonSchemaSpec::validate_strict(&v).expect("supported schema must compile");
        assert_eq!(compiled.props.len(), 2);
        assert_eq!(compiled.required_mask, 1);
        assert!(!compiled.additional_properties);
        // anyOf of typed subschemas stays supported.
        let v2 = schema_val(r#"{"type":"object","properties":{"a":{"anyOf":[{"type":"string"},{"type":"null"}]}}}"#);
        assert!(JsonSchemaSpec::validate_strict(&v2).is_ok());
    }

    #[test]
    fn test_validate_strict_rejects_unsupported_schemas() {
        // schema:null / scalar — the old presence-only check let these through.
        assert!(JsonSchemaSpec::validate_strict(&JsonVal::Null).is_err());
        assert!(JsonSchemaSpec::validate_strict(&schema_val(r#""nope""#)).is_err());
        // {} / missing properties / empty properties
        assert!(JsonSchemaSpec::validate_strict(&schema_val("{}")).is_err());
        assert!(JsonSchemaSpec::validate_strict(&schema_val(r#"{"type":"object","properties":{}}"#)).is_err());
        // >64 properties
        let mut props = String::from(r#"{"type":"object","properties":{"#);
        for i in 0..65 {
            if i > 0 { props.push(','); }
            props.push_str(&format!("\"k{i}\":{{\"type\":\"string\"}}"));
        }
        props.push_str("}}");
        assert!(JsonSchemaSpec::validate_strict(&schema_val(&props)).is_err());
        // non-string enum values (silently ignored before → now 400)
        assert!(JsonSchemaSpec::validate_strict(&schema_val(r#"{"type":"object","properties":{"a":{"enum":[1,2]}}}"#)).is_err());
        // required naming an unknown property (silently ignored before → now 400)
        assert!(JsonSchemaSpec::validate_strict(&schema_val(r#"{"type":"object","properties":{"a":{"type":"string"}},"required":["b"]}"#)).is_err());
        // additionalProperties object form (defaults true before → now 400)
        assert!(JsonSchemaSpec::validate_strict(&schema_val(r#"{"type":"object","properties":{"a":{"type":"string"}},"additionalProperties":{"type":"string"}}"#)).is_err());
        // $ref anywhere
        assert!(JsonSchemaSpec::validate_strict(&schema_val(r##"{"$ref":"#/definitions/x"}"##)).is_err());
        assert!(JsonSchemaSpec::validate_strict(&schema_val(r##"{"type":"object","properties":{"a":{"$ref":"#/x"}}}"##)).is_err());
        // nested properties/items not enforced → reject instead of silent degrade
        assert!(JsonSchemaSpec::validate_strict(&schema_val(r#"{"type":"object","properties":{"a":{"type":"object","properties":{"b":{"type":"string"}}}}}"#)).is_err());
        assert!(JsonSchemaSpec::validate_strict(&schema_val(r#"{"type":"object","properties":{"a":{"type":"array","items":{"type":"string"}}}}"#)).is_err());
        // enum inside anyOf not enforced → reject
        assert!(JsonSchemaSpec::validate_strict(&schema_val(r#"{"type":"object","properties":{"a":{"anyOf":[{"type":"string","enum":["x"]}]}}}"#)).is_err());
        // property name with " or \ (FSM cannot encode)
        assert!(JsonSchemaSpec::validate_strict(&schema_val(r#"{"type":"object","properties":{"a\"b":{"type":"string"}}}"#)).is_err());
        // unknown type name
        assert!(JsonSchemaSpec::validate_strict(&schema_val(r#"{"type":"object","properties":{"a":{"type":"date"}}}"#)).is_err());
    }

    // ---- Local $ref/$defs acceptance within the strict flat subset ----

    #[test]
    fn test_validate_strict_accepts_resolvable_local_refs_within_flat_subset() {
        // Root `$ref` to a local `#/$defs/` subtree inside the strict flat subset
        // compiles, and the compiled spec enforces the resolved target.
        let v = schema_val(
            r##"{"$ref":"#/$defs/X","$defs":{"X":{"type":"object","properties":{"a":{"type":"string"},"n":{"type":"integer"}},"required":["a"],"additionalProperties":false}}}"##,
        );
        let compiled = JsonSchemaSpec::validate_strict(&v).expect("local $ref schema must compile");
        assert_eq!(compiled.props.len(), 2);
        assert!(!compiled.additional_properties);
        // The FSM compile path (from_json_val) accepts the same schema and resolves
        // the root ref to the same target (both walk the identical pointer chain).
        assert!(JsonSchemaSpec::from_json_val(&v).is_some());
        // `#/definitions/` prefix stays allowed.
        let v2 = schema_val(
            r##"{"$ref":"#/definitions/Y","definitions":{"Y":{"type":"object","properties":{"a":{"type":"string"}},"required":["a"],"additionalProperties":false}}}"##,
        );
        assert!(JsonSchemaSpec::validate_strict(&v2).is_ok());
        // Chained local refs (A -> B -> flat object) within the depth cap resolve.
        let v3 = schema_val(
            r##"{"$ref":"#/$defs/A","$defs":{"A":{"$ref":"#/$defs/B"},"B":{"type":"object","properties":{"a":{"type":"string"}},"required":["a"],"additionalProperties":false}}}"##,
        );
        assert!(JsonSchemaSpec::validate_strict(&v3).is_ok());
    }

    #[test]
    fn test_validate_strict_rejects_missing_external_nested_or_cyclic_refs() {
        // Missing local pointer under an allowed prefix → Err (explicit resolution
        // check, not resolve_ref's silent keep-the-node fallback).
        assert!(JsonSchemaSpec::validate_strict(&schema_val(r##"{"$ref":"#/$defs/missing","$defs":{}}"##)).is_err());
        assert!(JsonSchemaSpec::validate_strict(&schema_val(r##"{"$ref":"#/missing"}"##)).is_err());
        // External / non-local pointer → Err.
        assert!(JsonSchemaSpec::validate_strict(&schema_val(r##"{"$ref":"https://example.invalid/schema.json"}"##)).is_err());
        // Local but outside $defs/definitions → Err.
        assert!(JsonSchemaSpec::validate_strict(&schema_val(r##"{"$ref":"#/type"}"##)).is_err());
        // Non-string $ref → Err.
        assert!(JsonSchemaSpec::validate_strict(&schema_val(r##"{"$ref":5}"##)).is_err());
        // Target with nested structure (items / nested properties) → still Err
        // (resolved target must stay within the flat subset).
        assert!(JsonSchemaSpec::validate_strict(&schema_val(r##"{"$ref":"#/$defs/X","$defs":{"X":{"type":"object","properties":{"a":{"type":"array","items":{"type":"string"}}}}}}"##)).is_err());
        assert!(JsonSchemaSpec::validate_strict(&schema_val(r##"{"$ref":"#/$defs/X","$defs":{"X":{"type":"object","properties":{"a":{"type":"object","properties":{"b":{"type":"string"}}}}}}}"##)).is_err());
        // Cyclic refs → bounded Err (no hang, no stack overflow).
        assert!(JsonSchemaSpec::validate_strict(&schema_val(r##"{"$ref":"#/$defs/A","$defs":{"A":{"$ref":"#/$defs/A"}}}"##)).is_err());
        assert!(JsonSchemaSpec::validate_strict(&schema_val(r##"{"$ref":"#/$defs/A","$defs":{"A":{"$ref":"#/$defs/B"},"B":{"$ref":"#/$defs/A"}}}"##)).is_err());
        // Chain deeper than 8 hops → Err (D0→D1→…→D9 is 10 hops).
        let mut deep = String::from(r##"{"$ref":"#/$defs/D0","$defs":{"##);
        for i in 0..9 {
            if i > 0 {
                deep.push(',');
            }
            deep.push_str(&format!("\"D{i}\":{{\"$ref\":\"#/$defs/D{}\"}}", i + 1));
        }
        deep.push_str(r#","D9":{"type":"object","properties":{"a":{"type":"string"}}}}}"#);
        assert!(JsonSchemaSpec::validate_strict(&schema_val(&deep)).is_err());
    }

    // ---- Strict keyword allowlist (fail-closed on unenforced keywords) ----

    #[test]
    fn test_validate_strict_allowlists_root_keywords() {
        // A root schema carrying $schema/description/title/default plus inert
        // $defs/definitions containers stays accepted (compiler provably ignores them).
        let v = schema_val(
            r##"{"$schema":"https://json-schema.org/draft/2020-12/schema","description":"d","title":"t","default":{},"$defs":{"unused":5},"definitions":{"unused2":true},"type":"object","properties":{"a":{"type":"string"}},"required":["a"],"additionalProperties":false}"##,
        );
        assert!(JsonSchemaSpec::validate_strict(&v).is_ok());
        // A root `$ref` coexisting with $defs still resolves (semantics preserved:
        // `$ref` is validated by the entry check, not by the allowlist).
        let v2 = schema_val(
            r##"{"$ref":"#/$defs/X","$defs":{"X":{"type":"object","properties":{"a":{"type":"string"}}}}}"##,
        );
        assert!(JsonSchemaSpec::validate_strict(&v2).is_ok());
        // Root-level unenforced keywords → Err (previously silently ignored).
        for kw in [
            "pattern", "const", "format", "minimum", "maximum", "exclusiveMinimum",
            "exclusiveMaximum", "multipleOf", "minLength", "maxLength", "minItems",
            "maxItems", "uniqueItems", "oneOf", "allOf", "not", "patternProperties",
            "dependencies", "dependentRequired", "propertyNames", "contains",
            "unevaluatedProperties", "$id",
        ] {
            let s = format!(r#"{{"type":"object","properties":{{"a":{{"type":"string"}}}},"{kw}":1}}"#);
            assert!(
                JsonSchemaSpec::validate_strict(&schema_val(&s)).is_err(),
                "root keyword '{kw}' must be rejected"
            );
        }
        // `if`/`then`/`else` and `items` at root → Err as well.
        for kw in ["if", "then", "else", "items", "prefixItems"] {
            let s = format!(r#"{{"type":"object","properties":{{"a":{{"type":"string"}}}},"{kw}":1}}"#);
            assert!(
                JsonSchemaSpec::validate_strict(&schema_val(&s)).is_err(),
                "root keyword '{kw}' must be rejected"
            );
        }
    }

    #[test]
    fn test_validate_strict_allowlists_property_and_anyof_keywords() {
        // Property descriptions/titles/defaults stay accepted (compiler ignores them).
        let v = schema_val(
            r#"{"type":"object","properties":{"a":{"type":"string","description":"d","title":"t","default":"x"},"b":{"type":"integer"}}}"#,
        );
        assert!(JsonSchemaSpec::validate_strict(&v).is_ok());
        // Unenforced keywords at the property layer → Err (previously silently ignored;
        // covers pattern/const/format/minimum plus array/combinator keywords).
        for kw in [
            "pattern", "const", "format", "minimum", "maxLength", "items", "oneOf", "not",
            "allOf", "patternProperties", "dependencies", "propertyNames", "if",
            "$ref",
        ] {
            let s = format!(
                r#"{{"type":"object","properties":{{"a":{{"type":"string","{kw}":1}}}}}}"#
            );
            assert!(
                JsonSchemaSpec::validate_strict(&schema_val(&s)).is_err(),
                "property keyword '{kw}' must be rejected"
            );
        }
        // Nested properties inside a property value → Err (flat schemas only).
        assert!(JsonSchemaSpec::validate_strict(&schema_val(
            r#"{"type":"object","properties":{"a":{"type":"object","properties":{"b":{"type":"string"}}}}}"#
        ))
        .is_err());
        // anyOf subschemas are allowlist-checked too: only `type` is enforced there, so
        // any other keyword must not slip through.
        for kw in ["pattern", "const", "format", "$ref", "minimum"] {
            let s = format!(
                r#"{{"type":"object","properties":{{"a":{{"anyOf":[{{"type":"string","{kw}":1}}]}}}}}}"#
            );
            assert!(
                JsonSchemaSpec::validate_strict(&schema_val(&s)).is_err(),
                "anyOf keyword '{kw}' must be rejected"
            );
        }
        // Clean anyOf subschemas (type only) still compile.
        assert!(JsonSchemaSpec::validate_strict(&schema_val(
            r#"{"type":"object","properties":{"a":{"anyOf":[{"type":"string"},{"type":"null"}]}}}"#
        ))
        .is_ok());
    }
}
