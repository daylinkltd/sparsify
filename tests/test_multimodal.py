"""Multimodal catalog + routing: image/video entries carry modality and
engine metadata, the registry recognizes diffusers-style model dirs, and
text-vs-image requests route to the right endpoint with honest errors."""
import json

from sparsify.backends.image_backend import (ImageEngineNotWired,
                                             get_image_backend)
from sparsify.runtime import model_registry as reg


# ── catalog metadata ─────────────────────────────────────────────────────

def test_image_and_video_aliases_have_modality_and_engine():
    non_text = {a: e for a, e in reg.KNOWN_ALIASES.items()
                if e.get("modality", "text") != "text"}
    assert non_text, "catalog should carry image/video entries"
    for alias, e in non_text.items():
        assert e["modality"] in ("image", "video"), alias
        assert e.get("engine"), f"{alias} needs an engine"
        assert "gated" in e, f"{alias} needs a gated flag"
        # honesty: nothing multimodal is marked verified until someone runs it
        assert e["tested"] is False, alias


def test_modality_helpers_accept_alias_and_hf_id():
    assert reg.modality_of("flux:schnell") == "image"
    assert reg.modality_of("black-forest-labs/FLUX.1-schnell") == "image"
    assert reg.modality_of("wan:2.2-a14b") == "video"
    assert reg.modality_of("qwen:30b") == "text"
    assert reg.modality_of("some/unknown-repo") == "text"
    assert reg.engine_of("flux:dev") == "mflux"
    assert reg.engine_of("qwen:30b") is None


def test_wan_a14b_is_flagged_timestep_moe_not_llm_moe():
    e = reg.KNOWN_ALIASES["wan:2.2-a14b"]
    # the LLM expert pager must NOT pick this up; the timestep pager is
    # separate future work (docs/community_issues.md)
    assert e["moe"] is False and e.get("timestep_moe") is True


def test_text_entries_are_unchanged_by_default():
    e = reg.KNOWN_ALIASES["qwen:30b"]
    assert "modality" not in e and "engine" not in e


# ── model-directory detection ────────────────────────────────────────────

def test_is_model_dir_accepts_diffusers_layout(tmp_path):
    d = tmp_path / "black-forest-labs--FLUX.1-schnell"
    d.mkdir()
    assert not reg._is_model_dir(d)
    (d / "model_index.json").write_text("{}")
    assert reg._is_model_dir(d)


def test_is_model_dir_accepts_bare_weight_layout(tmp_path):
    d = tmp_path / "tencent--HunyuanVideo"
    (d / "sub").mkdir(parents=True)
    assert not reg._is_model_dir(d)
    (d / "sub" / "w.safetensors").write_bytes(b"x")
    assert reg._is_model_dir(d)


def test_local_model_complete_diffusers(tmp_path):
    from sparsify.cli import _local_model_complete
    d = tmp_path / "m"
    d.mkdir()
    (d / "model_index.json").write_text(json.dumps({
        "_class_name": "FluxPipeline",
        "transformer": ["diffusers", "FluxTransformer2DModel"],
        "feature_extractor": [None, None],   # null component is not required
    }))
    assert not _local_model_complete(d)      # transformer/ missing
    (d / "transformer").mkdir()
    (d / "transformer" / "w.safetensors").write_bytes(b"x")
    assert _local_model_complete(d)


# ── engine dispatch ──────────────────────────────────────────────────────

def test_unwired_engines_raise_honest_error():
    for engine in ("diffusers", "diffusionkit", "transformers", ""):
        try:
            get_image_backend(engine)
            raise AssertionError(f"{engine!r} should not be wired")
        except ImageEngineNotWired as exc:
            assert "not wired" in str(exc)


def test_mflux_backend_reports_missing_dependency_clearly():
    backend = get_image_backend("mflux")
    try:
        import mflux  # noqa: F401
    except ImportError:
        try:
            backend.load_model("flux:schnell")
            raise AssertionError("should raise without mflux installed")
        except RuntimeError as exc:
            assert "sparsify[image]" in str(exc)
