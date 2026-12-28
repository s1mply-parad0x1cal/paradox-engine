#!/usr/bin/env python3
"""Validate Paradox Engine JSON manifests, Draft 2020-12 schemas, profiles, and doc/license invariants."""
from __future__ import annotations

import argparse
import glob
import json
import pathlib
import re
import subprocess
import sys
from typing import Any

try:
    import jsonschema  # type: ignore[import-not-found]
except ImportError:
    jsonschema = None


def _check_type(val: Any, expected: str) -> bool:
    if expected == "object":
        return isinstance(val, dict)
    if expected == "array":
        return isinstance(val, list)
    if expected == "string":
        return isinstance(val, str)
    if expected == "boolean":
        return isinstance(val, bool)
    if expected == "integer":
        return isinstance(val, int) and not isinstance(val, bool)
    if expected == "number":
        return isinstance(val, (int, float)) and not isinstance(val, bool)
    if expected == "null":
        return val is None
    raise ValueError(f"Unsupported schema type: {expected}")


def _validate_schema_node(instance: Any, schema: dict[str, Any], root_schema: dict[str, Any], path: str = "$") -> None:
    if "$ref" in schema:
        ref = schema["$ref"]
        if not ref.startswith("#/"):
            raise ValueError(f"{path}: unsupported external $ref {ref}")
        target: Any = root_schema
        for part in ref[2:].split("/"):
            target = target[part]
        _validate_schema_node(instance, target, root_schema, path)
        return

    if "type" in schema:
        t = schema["type"]
        allowed = [t] if isinstance(t, str) else list(t)
        if not any(_check_type(instance, k) for k in allowed):
            raise AssertionError(f"{path}: expected type {allowed}, got {type(instance).__name__}")

    if "const" in schema and instance != schema["const"]:
        raise AssertionError(f"{path}: expected const {schema['const']!r}, got {instance!r}")

    if "enum" in schema and instance not in schema["enum"]:
        raise AssertionError(f"{path}: value {instance!r} not in enum {schema['enum']!r}")

    if isinstance(instance, str):
        if "minLength" in schema and len(instance) < schema["minLength"]:
            raise AssertionError(f"{path}: string shorter than minLength {schema['minLength']}")
        if "maxLength" in schema and len(instance) > schema["maxLength"]:
            raise AssertionError(f"{path}: string longer than maxLength {schema['maxLength']}")
        if "pattern" in schema and re.search(schema["pattern"], instance) is None:
            raise AssertionError(f"{path}: {instance!r} does not match pattern {schema['pattern']!r}")

    if isinstance(instance, (int, float)) and not isinstance(instance, bool):
        if "minimum" in schema and instance < schema["minimum"]:
            raise AssertionError(f"{path}: {instance} < minimum {schema['minimum']}")
        if "maximum" in schema and instance > schema["maximum"]:
            raise AssertionError(f"{path}: {instance} > maximum {schema['maximum']}")

    if isinstance(instance, list):
        if "minItems" in schema and len(instance) < schema["minItems"]:
            raise AssertionError(f"{path}: array length {len(instance)} < minItems {schema['minItems']}")
        if "maxItems" in schema and len(instance) > schema["maxItems"]:
            raise AssertionError(f"{path}: array length {len(instance)} > maxItems {schema['maxItems']}")
        if "items" in schema:
            for idx, elem in enumerate(instance):
                _validate_schema_node(elem, schema["items"], root_schema, f"{path}[{idx}]")

    if isinstance(instance, dict):
        if "minProperties" in schema and len(instance) < schema["minProperties"]:
            raise AssertionError(f"{path}: object has fewer than {schema['minProperties']} properties")
        for req in schema.get("required", ()):
            if req not in instance:
                raise AssertionError(f"{path}: missing required property {req!r}")
        props = schema.get("properties", {})
        addl = schema.get("additionalProperties", True)
        for k, v in instance.items():
            if k in props:
                _validate_schema_node(v, props[k], root_schema, f"{path}.{k}")
            elif addl is False:
                raise AssertionError(f"{path}: unexpected additional property {k!r}")
            elif isinstance(addl, dict):
                _validate_schema_node(v, addl, root_schema, f"{path}.{k}")


def validate_against_schema(instance: Any, schema_path: pathlib.Path) -> None:
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    if jsonschema is not None:
        jsonschema.Draft202012Validator(schema).validate(instance)
    _validate_schema_node(instance, schema, schema, schema_path.name)


_CLAUSE_RE = re.compile(r"^(>=|>|<=|<|==)(\d+)\.(\d+)\.(\d+)$")


def validate_semver_range(expr: str, label: str) -> None:
    clauses = [c.strip() for c in expr.split(",") if c.strip()]
    assert clauses, f"Empty compatible_engine_range on {label}"
    lowers: list[tuple[tuple[int, int, int], bool]] = []
    uppers: list[tuple[tuple[int, int, int], bool]] = []
    exacts: list[tuple[int, int, int]] = []
    for clause in clauses:
        m = _CLAUSE_RE.fullmatch(clause)
        assert m is not None, f"Invalid semver range clause {clause!r} on {label}"
        op = m.group(1)
        ver = (int(m.group(2)), int(m.group(3)), int(m.group(4)))
        if op in (">=", ">"):
            lowers.append((ver, op == ">="))
        elif op in ("<=", "<"):
            uppers.append((ver, op == "<="))
        else:
            exacts.append(ver)
    if not exacts:
        assert lowers and uppers, f"compatible_engine_range must bound lower and upper versions on {label}: {expr!r}"
        lo_ver, lo_inc = max(lowers, key=lambda x: x[0])
        hi_ver, hi_inc = min(uppers, key=lambda x: x[0])
        assert lo_ver < hi_ver or (lo_ver == hi_ver and lo_inc and hi_inc), (
            f"Unsatisfiable compatible_engine_range on {label}: {expr!r}"
        )


def validate_doc_and_license_invariants(repo_root: pathlib.Path) -> str:
    lic_text = (repo_root / "LICENSE").read_text(encoding="utf-8")
    assert "Alibaba Cloud" not in lic_text, "Stale 'Alibaba Cloud' copyright line found in LICENSE"
    assert "Copyright 2026 Paradox Engine Contributors" in lic_text, "Missing Paradox Engine Contributors copyright in LICENSE"

    hw_tmpl = (repo_root / ".github/ISSUE_TEMPLATE/hardware-qualification.yml").read_text(encoding="utf-8")
    assert "L2 Bringup" in hw_tmpl and "L3 Bringup" not in hw_tmpl, (
        "Expected 'L2 Bringup' (and no 'L3 Bringup') in .github/ISSUE_TEMPLATE/hardware-qualification.yml"
    )

    probe_out = subprocess.check_output(
        [sys.executable, str(repo_root / "tools/paradox-probe"), "--version"],
        text=True,
    ).strip()
    m = re.fullmatch(r"paradox-probe\s+(\d+\.\d+\.\d+)", probe_out)
    assert m is not None, f"Unexpected paradox-probe --version output: {probe_out!r}"
    probe_ver = m.group(1)

    hw_doc = (repo_root / "docs/hardware-qualification.md").read_text(encoding="utf-8")
    assert f"v{probe_ver}" in hw_doc, f"docs/hardware-qualification.md missing current probe version v{probe_ver}"
    assert "v0.2.6" not in hw_doc, "Stale paradox-probe v0.2.6 reference remains in docs/hardware-qualification.md"

    audit = json.loads((repo_root / "docs/public-audit.json").read_text(encoding="utf-8"))
    assert audit.get("probe_version") == probe_ver, (
        f"docs/public-audit.json probe_version={audit.get('probe_version')!r} != {probe_ver!r}"
    )
    return probe_ver


def validate(repo_root: pathlib.Path) -> None:
    models_path = repo_root / "manifests/models.json"
    models_schema_path = repo_root / "manifests/models.schema.json"
    assert models_schema_path.is_file(), "Missing manifests/models.schema.json"
    m = json.loads(models_path.read_text(encoding="utf-8"))
    validate_against_schema(m, models_schema_path)
    assert m["schema_version"] == 1 and len(m["models"]) >= 7

    for entry in m["models"]:
        mid = entry["model_id"]
        assert re.fullmatch(r"[0-9a-f]{40}", entry["hf_revision"]), f"Invalid hf_revision on {mid}"
        assert entry["hf_revision"] != "0" * 40, f"Unpinned hf_revision on {mid}"
        validate_semver_range(entry["compatible_engine_range"], mid)
        if entry.get("topology") == "ENCODER":
            qp = "docs/v0.7/embeddinggemma2/p1-results.md"
            gate = json.loads((repo_root / "docs/v0.7/embeddinggemma2/receipts/p1/gate.json").read_text(encoding="utf-8"))
            assert gate["status"] == "PASS" and gate["image_sha256"] == entry["sha256"]
        else:
            qp = entry["sealed_panel_bf16_quality"]["quality_report_path"]
        assert (repo_root / qp).is_file(), f"Missing {qp}"
        for qm in entry["qualified_matrix"]:
            rp = qm["receipt_path"]
            assert (repo_root / rp).is_file(), f"Missing {rp}"
        if "cold_load_receipt_path" in entry:
            assert (repo_root / entry["cold_load_receipt_path"]).is_file(), f"Missing {entry['cold_load_receipt_path']}"
        vs = entry.get("vision_sidecar")
        assert isinstance(vs, dict), f"Missing vision_sidecar on {mid}"
        assert vs.get("pdxv_format_version") == 1
        assert vs.get("parent_pdx_sha256") == entry["sha256"]
        assert re.fullmatch(r"[0-9a-f]{64}", vs.get("sha256", ""))
        if entry.get("chat_template_family") == "gemma4_unified":
            assert entry["hf_repo"] == vs.get("hf_repo") == "s1mply-parad0x1cal/Gemma-4-12B-IT-IDP-PDX"
            assert entry["hf_revision"] == vs["hf_revision"]
            assert vs["vision_operator"] == "GEMMA4_UNIFIED_MM"
        else:
            assert vs.get("hf_repo") in (
                "s1mply-parad0x1cal/Muse-Glimmer-30B-IDP-PDX",
                "s1mply-parad0x1cal/Paradox-Vision-Sidecars-v0.8-PDXV",
            ), f"Unexpected vision_sidecar hf_repo on {mid}"
        assert re.fullmatch(r"[0-9a-f]{40}", vs.get("hf_revision", "")) and vs["hf_revision"] != "0" * 40
        vrp = vs["receipt_path"]
        assert (repo_root / vrp).is_file(), f"Missing {vrp}"

    up_path = repo_root / "manifests/upstream_preservation.json"
    up_schema_path = repo_root / "manifests/upstream_preservation.schema.json"
    assert up_schema_path.is_file(), "Missing manifests/upstream_preservation.schema.json"
    up = json.loads(up_path.read_text(encoding="utf-8"))
    validate_against_schema(up, up_schema_path)
    assert up["schema_version"] == 1 and len(up["repos"]) >= 6
    for r in up["repos"]:
        if r.get("role") != "preservation_non_apache":
            assert r["apache_2_0"] is True
        assert re.fullmatch(r"[0-9a-f]{40}", r["hf_revision"])

    g4 = json.loads((repo_root / "docs/v0.8/receipts/p4/gate.json").read_text(encoding="utf-8"))
    assert g4["verdict"] == "GATE_V8_P4_PASS" and g4["all_pass"] is True

    prof_schema_path = repo_root / "profiles/schema.json"
    assert prof_schema_path.is_file(), "Missing profiles/schema.json"
    profiles = 0
    for p in sorted(glob.glob(str(repo_root / "profiles/*.json"))):
        if p.endswith("schema.json"):
            continue
        d = json.loads(pathlib.Path(p).read_text(encoding="utf-8"))
        validate_against_schema(d, prof_schema_path)
        assert d["backend"] in ("cuda", "hip") and d["support_level"] in ("L1", "L2", "L3", "L4", "L5", "L6")
        profiles += 1
    assert profiles >= 10, f"Expected at least 10 architecture profiles, found {profiles}"

    probe_ver = validate_doc_and_license_invariants(repo_root)
    print(f"Manifest schemas, links, sidecars, probe v{probe_ver}, and {profiles} architecture profiles valid.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate Paradox Engine manifests, schemas, and profiles.")
    parser.add_argument(
        "--repo-root",
        type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parents[2],
        help="Repository root directory (default: repo containing this script)",
    )
    args = parser.parse_args()
    validate(args.repo_root.resolve())


if __name__ == "__main__":
    main()
