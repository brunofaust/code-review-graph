"""Tests for the TsconfigResolver class."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import pytest

from code_review_graph.graph import GraphStore
from code_review_graph.incremental import full_build, incremental_update
from code_review_graph.parser import CodeParser
from code_review_graph.tools.query import query_graph
from code_review_graph.tsconfig_resolver import TsconfigResolver

FIXTURES = Path(__file__).parent / "fixtures"


def _write_config(root: Path, name: str, paths: dict, base_url: str = ".") -> None:
    (root / name).write_text(
        json.dumps({"compilerOptions": {"baseUrl": base_url, "paths": paths}}),
        encoding="utf-8",
    )


def _guard_external_os_access(repo: Path, monkeypatch):
    """Fail if resolver path handling asks the OS about anything outside repo."""
    original_lstat = os.lstat
    original_readlink = os.readlink
    original_stat = os.stat
    readlink_calls: list[Path] = []

    def checked_path(raw_path) -> Path:
        path = Path(os.path.abspath(os.fspath(raw_path)))
        assert path == repo or repo in path.parents, f"external filesystem probe: {path}"
        return path

    def guarded_lstat(path, *args, **kwargs):
        checked_path(path)
        return original_lstat(path, *args, **kwargs)

    def guarded_readlink(path, *args, **kwargs):
        readlink_calls.append(checked_path(path))
        return original_readlink(path, *args, **kwargs)

    def guarded_stat(path, *args, **kwargs):
        checked_path(path)
        return original_stat(path, *args, **kwargs)

    monkeypatch.setattr(os, "lstat", guarded_lstat)
    monkeypatch.setattr(os, "readlink", guarded_readlink)
    monkeypatch.setattr(os, "stat", guarded_stat)
    return readlink_calls


def _swap_after_path_precheck(target: Path, replacement: Path, monkeypatch, lstat_count: int):
    """Replace target after legacy lstat or descriptor fstat verification."""
    original_lstat = os.lstat
    original_fstat = os.fstat
    target_identity = original_lstat(target)
    state = {"lstats": 0, "swapped": False}

    def swap() -> None:
        target.unlink()
        target.symlink_to(replacement)
        state["swapped"] = True

    def racing_lstat(path, *args, **kwargs):
        result = original_lstat(path, *args, **kwargs)
        if Path(path) == target and not state["swapped"]:
            state["lstats"] += 1
            if state["lstats"] == lstat_count:
                swap()
        return result

    def racing_fstat(fd):
        result = original_fstat(fd)
        if (
            not state["swapped"]
            and result.st_dev == target_identity.st_dev
            and result.st_ino == target_identity.st_ino
        ):
            swap()
        return result

    monkeypatch.setattr(os, "lstat", racing_lstat)
    monkeypatch.setattr(os, "fstat", racing_fstat)
    return state


class TestTsconfigResolver:
    def setup_method(self):
        self.resolver = TsconfigResolver(FIXTURES)

    def test_strip_jsonc_comments(self):
        text = '{\n  // comment\n  "key": "value" /* block */\n}'
        result = self.resolver._strip_jsonc_comments(text)
        assert "//" not in result
        assert "/*" not in result

    def test_strip_trailing_commas(self):
        text = '{"a": 1, "b": 2,}'
        result = self.resolver._strip_jsonc_comments(text)
        assert ",}" not in result

    def test_resolve_alias(self):
        importer = str(FIXTURES / "alias_importer.ts")
        result = self.resolver.resolve_alias("@/lib/utils", importer)
        assert result is not None
        assert result.endswith("utils.ts")

    def test_resolve_alias_nonexistent_returns_none(self):
        importer = str(FIXTURES / "alias_importer.ts")
        result = self.resolver.resolve_alias("@/nonexistent/module", importer)
        assert result is None

    def test_resolve_npm_package_returns_none(self):
        importer = str(FIXTURES / "alias_importer.ts")
        result = self.resolver.resolve_alias("react", importer)
        assert result is None

    def test_no_tsconfig_returns_none(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            file_path = str(Path(tmp_dir) / "file.ts")
            result = self.resolver.resolve_alias("@/foo", file_path)
        assert result is None

    def test_caching(self):
        importer = str(FIXTURES / "alias_importer.ts")
        self.resolver.resolve_alias("@/lib/utils", importer)
        cache_size_after_first = len(self.resolver._cache)
        assert cache_size_after_first >= 1
        self.resolver.resolve_alias("@/lib/utils", importer)
        assert len(self.resolver._cache) == cache_size_after_first


class TestJsconfigResolution:
    """Regression tests for issue #776: jsconfig.json path aliases."""

    def test_jsconfig_only_project_resolves_alias(self):
        """A plain-JS project declaring aliases only in jsconfig.json resolves them."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            _write_config(root, "jsconfig.json", {"@/*": ["src/*"]})
            target = root / "src" / "composables" / "useThing.js"
            target.parent.mkdir(parents=True)
            target.write_text("export function useThing() {}\n", encoding="utf-8")
            importer = root / "src" / "App.vue"
            importer.write_text("import '@/composables/useThing'\n", encoding="utf-8")

            result = TsconfigResolver(root).resolve_alias("@/composables/useThing", str(importer))
            assert result is not None
            assert Path(result) == target.resolve()

    def test_tsconfig_wins_over_jsconfig_in_same_dir(self):
        """When both configs exist in a directory, tsconfig.json takes precedence."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            _write_config(root, "tsconfig.json", {"@/*": ["ts_src/*"]})
            _write_config(root, "jsconfig.json", {"@/*": ["js_src/*"]})
            ts_target = root / "ts_src" / "mod.ts"
            ts_target.parent.mkdir(parents=True)
            ts_target.write_text("export const x = 1\n", encoding="utf-8")
            js_target = root / "js_src" / "mod.js"
            js_target.parent.mkdir(parents=True)
            js_target.write_text("export const x = 1\n", encoding="utf-8")
            importer = root / "main.ts"
            importer.write_text("import { x } from '@/mod'\n", encoding="utf-8")

            result = TsconfigResolver(root).resolve_alias("@/mod", str(importer))
            assert result is not None
            assert Path(result) == ts_target.resolve()

    def test_jsconfig_with_jsonc_comments_and_extends(self):
        """jsconfig files support JSONC comments and relative extends chains."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / "jsconfig.base.json").write_text(
                '{\n'
                '  // shared aliases\n'
                '  "compilerOptions": {\n'
                '    "baseUrl": ".",\n'
                '    "paths": {"@/*": ["src/*"],}\n'
                '  }\n'
                '}\n',
                encoding="utf-8",
            )
            (root / "jsconfig.json").write_text(
                '{"extends": "./jsconfig.base.json", "compilerOptions": {}}\n',
                encoding="utf-8",
            )
            target = root / "src" / "util.js"
            target.parent.mkdir(parents=True)
            target.write_text("export const u = 1\n", encoding="utf-8")
            importer = root / "src" / "app.js"
            importer.write_text("import { u } from '@/util'\n", encoding="utf-8")

            result = TsconfigResolver(root).resolve_alias("@/util", str(importer))
            assert result is not None
            assert Path(result) == target.resolve()


class TestBaseUrlResolution:
    """Non-relative specifiers resolve against baseUrl, as tsc resolves them."""

    def _project(self, root: Path, compiler_options: dict) -> Path:
        (root / "tsconfig.json").write_text(
            json.dumps({"compilerOptions": compiler_options}), encoding="utf-8",
        )
        target = root / "src" / "lib" / "util.ts"
        target.parent.mkdir(parents=True)
        target.write_text("export const util = 1;\n", encoding="utf-8")
        return target

    def test_base_url_without_paths_resolves(self, tmp_path):
        target = self._project(tmp_path, {"baseUrl": "./"})
        importer = tmp_path / "src" / "app.ts"
        result = TsconfigResolver(tmp_path).resolve_alias("src/lib/util", str(importer))
        assert result is not None
        assert Path(result) == target.resolve()

    def test_base_url_resolves_when_no_paths_pattern_matches(self, tmp_path):
        target = self._project(tmp_path, {"baseUrl": ".", "paths": {"@/*": ["src/*"]}})
        importer = tmp_path / "src" / "app.ts"
        result = TsconfigResolver(tmp_path).resolve_alias("src/lib/util", str(importer))
        assert result is not None
        assert Path(result) == target.resolve()

    def test_base_url_leaves_packages_unresolved(self, tmp_path):
        self._project(tmp_path, {"baseUrl": "./"})
        importer = tmp_path / "src" / "app.ts"
        assert TsconfigResolver(tmp_path).resolve_alias("react", str(importer)) is None

    def test_no_base_url_and_no_paths_returns_none(self, tmp_path):
        self._project(tmp_path, {"strict": True})
        importer = tmp_path / "src" / "app.ts"
        assert TsconfigResolver(tmp_path).resolve_alias("src/lib/util", str(importer)) is None

    def test_matched_pattern_stops_before_base_url(self, tmp_path):
        # tsc stops at a pattern that matched, so ``config`` is the npm package
        # here, not the local config/index.ts.
        self._project(tmp_path, {"baseUrl": ".", "paths": {"*": ["types/*"]}})
        local = tmp_path / "config" / "index.ts"
        local.parent.mkdir()
        local.write_text("export const config = 1;\n", encoding="utf-8")
        importer = tmp_path / "src" / "app.ts"
        assert TsconfigResolver(tmp_path).resolve_alias("config", str(importer)) is None

    def test_matched_pattern_with_a_missing_target_stops_before_base_url(self, tmp_path):
        self._project(tmp_path, {"baseUrl": ".", "paths": {"src/lib/*": ["missing/*"]}})
        importer = tmp_path / "src" / "app.ts"
        assert TsconfigResolver(tmp_path).resolve_alias("src/lib/util", str(importer)) is None

    def test_empty_base_url_is_the_config_directory(self, tmp_path):
        target = self._project(tmp_path, {"baseUrl": ""})
        importer = tmp_path / "src" / "app.ts"
        result = TsconfigResolver(tmp_path).resolve_alias("src/lib/util", str(importer))
        assert result == str(target.resolve())

    def test_inherited_base_url_resolves_from_the_config_declaring_it(self, tmp_path):
        target = self._project(tmp_path, {"baseUrl": "."})
        (tmp_path / "tsconfig.base.json").write_text(
            (tmp_path / "tsconfig.json").read_text(encoding="utf-8"), encoding="utf-8",
        )
        (tmp_path / "tsconfig.json").unlink()
        app = tmp_path / "apps" / "api"
        app.mkdir(parents=True)
        (app / "tsconfig.json").write_text(
            json.dumps({"extends": "../../tsconfig.base.json"}), encoding="utf-8",
        )
        importer = app / "main.ts"
        result = TsconfigResolver(tmp_path).resolve_alias("src/lib/util", str(importer))
        assert result == str(target.resolve())

    @pytest.mark.parametrize("escape", ["absolute", "dotdot"])
    def test_specifier_cannot_leave_base_url(self, tmp_path, escape):
        root = tmp_path / "repo"
        root.mkdir()
        self._project(root, {"baseUrl": "."})
        outside = tmp_path / "other" / "secret.ts"
        outside.parent.mkdir()
        outside.write_text("export const secret = 1;\n", encoding="utf-8")
        spec = str(outside) if escape == "absolute" else "src/../../other/secret"
        importer = root / "src" / "app.ts"
        assert TsconfigResolver(tmp_path).resolve_alias(spec, str(importer)) is None

    def test_specifier_into_an_ignored_directory_keeps_the_bare_edge(self, tmp_path):
        self._project(tmp_path, {"baseUrl": "."})
        (tmp_path / "composer.json").write_text("{}", encoding="utf-8")
        vendored = tmp_path / "vendor" / "lib" / "x.ts"
        vendored.parent.mkdir(parents=True)
        vendored.write_text("export const x = 1;\n", encoding="utf-8")
        importer = tmp_path / "src" / "app.ts"
        importer.write_text("import { x } from 'vendor/lib/x';\n", encoding="utf-8")
        _, edges = CodeParser(tmp_path).parse_file(importer)
        targets = [e.target for e in edges if e.kind == "IMPORTS_FROM"]
        assert targets == ["vendor/lib/x"]


class TestExtendsAnchoring:
    """``baseUrl``/``paths`` inherited through ``extends`` stay anchored to the
    config that declared them, as tsc resolves them.

    The jsconfig test above keeps the base and the child in one directory, where
    both anchors coincide; an Nx/Turborepo layout puts the base at the root and
    each app's config two levels down.
    """

    def _monorepo(self, root: Path, base_options: dict) -> Path:
        (root / "tsconfig.base.json").write_text(
            json.dumps({"compilerOptions": base_options}), encoding="utf-8",
        )
        target = root / "libs" / "shared" / "src" / "index.ts"
        target.parent.mkdir(parents=True)
        target.write_text("export const shared = 1;\n", encoding="utf-8")
        (root / "apps" / "api" / "src").mkdir(parents=True)
        return target

    def _app_config(self, root: Path, compiler_options: dict) -> Path:
        (root / "apps" / "api" / "tsconfig.json").write_text(
            json.dumps({
                "extends": "../../tsconfig.base.json",
                "compilerOptions": compiler_options,
            }),
            encoding="utf-8",
        )
        importer = root / "apps" / "api" / "src" / "main.ts"
        importer.write_text("import { shared } from '@acme/shared';\n", encoding="utf-8")
        return importer

    def test_inherited_base_url_resolves_from_the_base_config(self, tmp_path):
        target = self._monorepo(tmp_path, {
            "baseUrl": ".",
            "paths": {"@acme/shared": ["libs/shared/src/index.ts"]},
        })
        importer = self._app_config(tmp_path, {"outDir": "../../dist/apps/api"})

        result = TsconfigResolver(tmp_path).resolve_alias("@acme/shared", str(importer))
        assert result is not None
        assert Path(result) == target.resolve()

    def test_inherited_paths_without_base_url_resolve_from_the_base_config(self, tmp_path):
        target = self._monorepo(tmp_path, {
            "paths": {"@acme/shared": ["./libs/shared/src/index.ts"]},
        })
        importer = self._app_config(tmp_path, {})

        result = TsconfigResolver(tmp_path).resolve_alias("@acme/shared", str(importer))
        assert result is not None
        assert Path(result) == target.resolve()

    def test_child_that_redeclares_paths_keeps_its_own_anchor(self, tmp_path):
        target = self._monorepo(tmp_path, {
            "baseUrl": ".",
            "paths": {"@acme/shared": ["libs/shared/src/index.ts"]},
        })
        importer = self._app_config(tmp_path, {
            "baseUrl": ".",
            "paths": {"@acme/shared": ["../../libs/shared/src/index.ts"]},
        })

        result = TsconfigResolver(tmp_path).resolve_alias("@acme/shared", str(importer))
        assert result is not None
        assert Path(result) == target.resolve()

    def test_child_base_url_rebases_inherited_paths(self, tmp_path):
        self._monorepo(tmp_path, {
            "baseUrl": ".",
            "paths": {"@acme/local/*": ["lib/*"]},
        })
        local = tmp_path / "apps" / "api" / "src" / "lib" / "helper.ts"
        local.parent.mkdir(parents=True)
        local.write_text("export const helper = 1;\n", encoding="utf-8")
        importer = self._app_config(tmp_path, {"baseUrl": "src"})

        result = TsconfigResolver(tmp_path).resolve_alias("@acme/local/helper", str(importer))
        assert result is not None
        assert Path(result) == local.resolve()


def test_resolve_alias_probes_mts_and_cts(tmp_path):
    _write_config(tmp_path, "tsconfig.json", {"@lib/*": ["src/lib/*"]})
    lib = tmp_path / "src" / "lib"
    lib.mkdir(parents=True)
    (lib / "util.mts").write_text("export const f = 1;\n", encoding="utf-8")
    (lib / "legacy.cts").write_text("module.exports = {};\n", encoding="utf-8")
    importer = tmp_path / "src" / "app.ts"
    importer.write_text("", encoding="utf-8")
    resolver = TsconfigResolver(tmp_path)
    util = resolver.resolve_alias("@lib/util", str(importer))
    legacy = resolver.resolve_alias("@lib/legacy", str(importer))
    assert util is not None and util.endswith("util.mts")
    assert legacy is not None and legacy.endswith("legacy.cts")


# ---------------------------------------------------------------------------
# Edge cases for anchoring inherited baseUrl/paths (PR #1111, issue #1110)
# ---------------------------------------------------------------------------


def _write_json(path: Path, data: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _write_source(path: Path, text: str = "export const value = 1;\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


_SHARED_ALIAS = {"@acme/shared": ["libs/shared/src/index.ts"]}


class TestExtendsAnchoringEdgeCases:
    """Shapes of the extends chain beyond the four in ``TestExtendsAnchoring``.

    tsc resolves ``baseUrl`` against the config that declares it, and
    ``paths`` against ``baseUrl`` when the chain sets one, otherwise against
    the config that declares ``paths`` (PR #1111, issue #1110).
    """

    def test_anchor_survives_a_middle_config_that_declares_neither(self, tmp_path):
        target = _write_source(tmp_path / "libs" / "shared" / "src" / "index.ts")
        _write_json(tmp_path / "tsconfig.base.json", {
            "compilerOptions": {"baseUrl": ".", "paths": _SHARED_ALIAS},
        })
        _write_json(tmp_path / "packages" / "config" / "lib.json", {
            "extends": "../../tsconfig.base.json",
            "compilerOptions": {"strict": True},
        })
        # Suffix-less extends: ``.json`` is appended, as tsc does.
        _write_json(tmp_path / "apps" / "api" / "tsconfig.json", {
            "extends": "../../packages/config/lib",
        })
        importer = _write_source(tmp_path / "apps" / "api" / "src" / "main.ts")

        result = TsconfigResolver(tmp_path).resolve_alias("@acme/shared", str(importer))
        assert result is not None
        assert Path(result) == target.resolve()

    @pytest.mark.parametrize("extends", [
        "../../tsconfig.base",
        "../../tsconfig.base.json",
        "../../tsconfig.base/",
    ])
    def test_suffix_less_extends_with_a_dotted_stem_appends_json(
        self, tmp_path, extends,
    ):
        # tsc tries the path as written, then with ".json" appended, so
        # "tsconfig.base" finds tsconfig.base.json even though it has a suffix.
        target = _write_source(tmp_path / "libs" / "shared" / "src" / "index.ts")
        _write_json(tmp_path / "tsconfig.base.json", {
            "compilerOptions": {"baseUrl": ".", "paths": _SHARED_ALIAS},
        })
        _write_json(tmp_path / "apps" / "api" / "tsconfig.json", {"extends": extends})
        importer = _write_source(tmp_path / "apps" / "api" / "src" / "main.ts")

        result = TsconfigResolver(tmp_path).resolve_alias("@acme/shared", str(importer))
        assert result is not None
        assert Path(result) == target.resolve()

    def test_suffix_less_extends_prefers_the_file_as_written(self, tmp_path):
        # A config file without an extension wins over the ".json" one, as in tsc.
        target = _write_source(tmp_path / "libs" / "shared" / "src" / "index.ts")
        _write_json(tmp_path / "base", {
            "compilerOptions": {"baseUrl": ".", "paths": _SHARED_ALIAS},
        })
        _write_json(tmp_path / "base.json", {"compilerOptions": {"strict": True}})
        _write_json(tmp_path / "apps" / "api" / "tsconfig.json", {"extends": "../../base"})
        importer = _write_source(tmp_path / "apps" / "api" / "src" / "main.ts")

        result = TsconfigResolver(tmp_path).resolve_alias("@acme/shared", str(importer))
        assert result is not None
        assert Path(result) == target.resolve()

    def test_paths_without_base_url_anchor_at_the_middle_config_declaring_them(
        self, tmp_path,
    ):
        target = _write_source(tmp_path / "libs" / "shared" / "src" / "index.ts")
        _write_json(tmp_path / "tsconfig.base.json", {"compilerOptions": {"strict": True}})
        _write_json(tmp_path / "configs" / "tsconfig.paths.json", {
            "extends": "../tsconfig.base.json",
            "compilerOptions": {
                "paths": {"@acme/shared": ["../libs/shared/src/index.ts"]},
            },
        })
        _write_json(tmp_path / "apps" / "api" / "tsconfig.json", {
            "extends": "../../configs/tsconfig.paths.json",
        })
        importer = _write_source(tmp_path / "apps" / "api" / "src" / "main.ts")

        result = TsconfigResolver(tmp_path).resolve_alias("@acme/shared", str(importer))
        assert result is not None
        assert Path(result) == target.resolve()

    def test_base_url_pointing_out_of_a_sibling_config_directory(self, tmp_path):
        shared = _write_source(tmp_path / "libs" / "shared" / "src" / "index.ts")
        _write_json(tmp_path / "config" / "tsconfig.base.json", {
            "compilerOptions": {"baseUrl": "..", "paths": {"@acme/*": ["libs/*/src"]}},
        })
        _write_json(tmp_path / "apps" / "api" / "tsconfig.json", {
            "extends": "../../config/tsconfig.base.json",
        })
        importer = _write_source(tmp_path / "apps" / "api" / "src" / "main.ts")

        result = TsconfigResolver(tmp_path).resolve_alias("@acme/shared", str(importer))
        assert result is not None
        assert Path(result) == shared.resolve()

    def test_inherited_base_url_anchors_paths_the_child_declares(self, tmp_path):
        target = _write_source(tmp_path / "libs" / "shared" / "src" / "index.ts")
        _write_json(tmp_path / "tsconfig.base.json", {"compilerOptions": {"baseUrl": "."}})
        _write_json(tmp_path / "apps" / "api" / "tsconfig.json", {
            "extends": "../../tsconfig.base.json",
            "compilerOptions": {"paths": _SHARED_ALIAS},
        })
        importer = _write_source(tmp_path / "apps" / "api" / "src" / "main.ts")

        result = TsconfigResolver(tmp_path).resolve_alias("@acme/shared", str(importer))
        assert result is not None
        assert Path(result) == target.resolve()

    def test_child_paths_without_any_base_url_anchor_at_the_child(self, tmp_path):
        # The base's own target exists too, so resolving it would be a wrong hit.
        _write_source(tmp_path / "libs" / "shared" / "src" / "index.ts")
        _write_json(tmp_path / "tsconfig.base.json", {
            "compilerOptions": {"paths": {"@acme/shared": ["./libs/shared/src/index.ts"]}},
        })
        local = _write_source(tmp_path / "apps" / "api" / "local" / "shared.ts")
        _write_json(tmp_path / "apps" / "api" / "tsconfig.json", {
            "extends": "../../tsconfig.base.json",
            "compilerOptions": {"paths": {"@acme/shared": ["./local/shared"]}},
        })
        importer = _write_source(tmp_path / "apps" / "api" / "src" / "main.ts")

        result = TsconfigResolver(tmp_path).resolve_alias("@acme/shared", str(importer))
        assert result is not None
        assert Path(result) == local.resolve()

    def test_child_empty_paths_drops_inherited_aliases(self, tmp_path):
        _write_source(tmp_path / "libs" / "shared" / "src" / "index.ts")
        _write_json(tmp_path / "tsconfig.base.json", {
            "compilerOptions": {"baseUrl": ".", "paths": _SHARED_ALIAS},
        })
        _write_json(tmp_path / "apps" / "api" / "tsconfig.json", {
            "extends": "../../tsconfig.base.json",
            "compilerOptions": {"paths": {}},
        })
        importer = _write_source(tmp_path / "apps" / "api" / "src" / "main.ts")

        assert TsconfigResolver(tmp_path).resolve_alias("@acme/shared", str(importer)) is None

    def test_inherited_wildcards_probe_extensions_and_directory_index(self, tmp_path):
        button = _write_source(tmp_path / "libs" / "ui" / "src" / "Button.tsx")
        data = _write_source(tmp_path / "libs" / "data" / "src" / "index.ts")
        _write_json(tmp_path / "tsconfig.base.json", {
            "compilerOptions": {
                "baseUrl": ".",
                "paths": {"@acme/ui/*": ["libs/ui/src/*"], "@acme/*": ["libs/*/src"]},
            },
        })
        _write_json(tmp_path / "apps" / "web" / "tsconfig.json", {
            "extends": "../../tsconfig.base.json",
        })
        importer = _write_source(tmp_path / "apps" / "web" / "src" / "page.tsx")
        resolver = TsconfigResolver(tmp_path)

        assert resolver.resolve_alias("@acme/ui/Button", str(importer)) == str(button.resolve())
        assert resolver.resolve_alias("@acme/data", str(importer)) == str(data.resolve())
        assert resolver.resolve_alias("@acme/missing", str(importer)) is None

    def test_unicode_and_spaces_in_every_directory(self, tmp_path):
        root = tmp_path / "mono répo"
        target = _write_source(root / "libs" / "ünï code" / "src" / "index.ts")
        _write_json(root / "tsconfig.base.json", {
            "compilerOptions": {
                "baseUrl": ".",
                "paths": {"@acme/ünï": ["libs/ünï code/src/index.ts"]},
            },
        })
        _write_json(root / "apps" / "wéb app" / "tsconfig.json", {
            "extends": "../../tsconfig.base.json",
        })
        importer = _write_source(root / "apps" / "wéb app" / "src" / "main.ts")

        result = TsconfigResolver(tmp_path).resolve_alias("@acme/ünï", str(importer))
        assert result is not None
        assert Path(result) == target.resolve()

    def test_jsconfig_child_extending_a_root_base(self, tmp_path):
        target = _write_source(tmp_path / "packages" / "utils" / "index.js")
        _write_json(tmp_path / "jsconfig.base.json", {
            "compilerOptions": {"baseUrl": ".", "paths": {"~utils": ["packages/utils"]}},
        })
        _write_json(tmp_path / "apps" / "site" / "jsconfig.json", {
            "extends": "../../jsconfig.base.json",
        })
        importer = _write_source(tmp_path / "apps" / "site" / "src" / "App.vue")

        result = TsconfigResolver(tmp_path).resolve_alias("~utils", str(importer))
        assert result is not None
        assert Path(result) == target.resolve()

    def test_several_apps_share_one_base_and_repeat_lookups(self, tmp_path):
        target = _write_source(tmp_path / "libs" / "shared" / "src" / "index.ts")
        _write_json(tmp_path / "tsconfig.base.json", {
            "compilerOptions": {"baseUrl": ".", "paths": _SHARED_ALIAS},
        })
        importers = []
        for app, extends in (
            ("apps/api", "../../tsconfig.base.json"),
            ("apps/web", "../../tsconfig.base.json"),
            ("apps/admin/portal", "../../../tsconfig.base.json"),
        ):
            _write_json(tmp_path / app / "tsconfig.json", {"extends": extends})
            importers.append(_write_source(tmp_path / app / "src" / "main.ts"))

        resolver = TsconfigResolver(tmp_path)
        for _ in range(2):
            for importer in importers:
                result = resolver.resolve_alias("@acme/shared", str(importer))
                assert result is not None
                assert Path(result) == target.resolve()

    @pytest.mark.parametrize("extends", [
        "../../missing.base.json",
        ["../../tsconfig.base.json"],
        "@tsconfig/node20/tsconfig.json",
    ], ids=["missing-file", "array-form", "package"])
    def test_unfollowed_extends_keep_the_childs_own_anchor(self, tmp_path, extends):
        _write_source(tmp_path / "libs" / "shared" / "src" / "index.ts")
        _write_json(tmp_path / "tsconfig.base.json", {
            "compilerOptions": {"baseUrl": ".", "paths": _SHARED_ALIAS},
        })
        util = _write_source(tmp_path / "apps" / "api" / "src" / "util.ts")
        _write_json(tmp_path / "apps" / "api" / "tsconfig.json", {
            "extends": extends,
            "compilerOptions": {"paths": {"@app/*": ["./src/*"]}},
        })
        importer = _write_source(tmp_path / "apps" / "api" / "src" / "main.ts")
        resolver = TsconfigResolver(tmp_path)

        assert resolver.resolve_alias("@app/util", str(importer)) == str(util.resolve())
        # Array-form and package extends are out of scope (#1110), so the
        # base's alias stays unresolved instead of resolving somewhere wrong.
        assert resolver.resolve_alias("@acme/shared", str(importer)) is None

    def test_extends_cycle_terminates_with_the_declaring_anchor(self, tmp_path):
        target = _write_source(tmp_path / "libs" / "shared" / "src" / "index.ts")
        _write_json(tmp_path / "tsconfig.base.json", {
            "extends": "./apps/api/tsconfig.json",
            "compilerOptions": {"baseUrl": ".", "paths": _SHARED_ALIAS},
        })
        _write_json(tmp_path / "apps" / "api" / "tsconfig.json", {
            "extends": "../../tsconfig.base.json",
        })
        importer = _write_source(tmp_path / "apps" / "api" / "src" / "main.ts")

        result = TsconfigResolver(tmp_path).resolve_alias("@acme/shared", str(importer))
        assert result is not None
        assert Path(result) == target.resolve()

    def test_invalid_base_json_falls_back_to_the_childs_own_config(self, tmp_path):
        (tmp_path / "tsconfig.base.json").write_text("{ not json", encoding="utf-8")
        util = _write_source(tmp_path / "apps" / "api" / "src" / "util.ts")
        _write_json(tmp_path / "apps" / "api" / "tsconfig.json", {
            "extends": "../../tsconfig.base.json",
            "compilerOptions": {"paths": {"@app/*": ["./src/*"]}},
        })
        importer = _write_source(tmp_path / "apps" / "api" / "src" / "main.ts")
        resolver = TsconfigResolver(tmp_path)

        assert resolver.resolve_alias("@app/util", str(importer)) == str(util.resolve())
        assert resolver.resolve_alias("@acme/shared", str(importer)) is None

    def test_internal_anchor_keys_in_a_user_config_are_ignored(self, tmp_path):
        target = _write_source(tmp_path / "libs" / "shared" / "src" / "index.ts")
        decoy_root = tmp_path / "decoy"
        _write_source(decoy_root / "libs" / "shared" / "src" / "index.ts")
        _write_json(tmp_path / "tsconfig.base.json", {
            "_base_url_dir": str(decoy_root),
            "_paths_dir": str(decoy_root),
            "compilerOptions": {"paths": {"@acme/shared": ["./libs/shared/src/index.ts"]}},
        })
        _write_json(tmp_path / "apps" / "api" / "tsconfig.json", {
            "extends": "../../tsconfig.base.json",
            "_tsconfig_dir": str(decoy_root),
        })
        importer = _write_source(tmp_path / "apps" / "api" / "src" / "main.ts")

        result = TsconfigResolver(tmp_path).resolve_alias("@acme/shared", str(importer))
        assert result is not None
        assert Path(result) == target.resolve()

    @pytest.mark.parametrize("child_options", [
        {"baseUrl": 1},
        [],
        "not-an-object",
    ], ids=["int-baseUrl", "list-options", "string-options"])
    def test_malformed_child_options_never_raise(self, tmp_path, child_options):
        target = _write_source(tmp_path / "libs" / "shared" / "src" / "index.ts")
        _write_json(tmp_path / "tsconfig.base.json", {
            "compilerOptions": {"baseUrl": ".", "paths": _SHARED_ALIAS},
        })
        _write_json(tmp_path / "apps" / "api" / "tsconfig.json", {
            "extends": "../../tsconfig.base.json",
            "compilerOptions": child_options,
        })
        importer = _write_source(tmp_path / "apps" / "api" / "src" / "main.ts")

        result = TsconfigResolver(tmp_path).resolve_alias("@acme/shared", str(importer))
        # tsc rejects these options (``"baseUrl": null`` is different: it
        # unsets the inherited value, see TestExtendsAnchoringMatchesTsc). The
        # resolver must not crash and must not point anywhere but the target.
        assert result in (None, str(target.resolve()))

    def test_deep_extends_chain_keeps_the_root_anchor(self, tmp_path):
        target = _write_source(tmp_path / "libs" / "shared" / "src" / "index.ts")
        _write_json(tmp_path / "tsconfig.base.json", {
            "compilerOptions": {"baseUrl": ".", "paths": _SHARED_ALIAS},
        })
        previous = "../tsconfig.base.json"
        for level in range(40):
            _write_json(tmp_path / "configs" / f"tsconfig.{level}.json", {
                "extends": previous if level == 0 else f"./tsconfig.{level - 1}.json",
                "compilerOptions": {"strict": level % 2 == 0},
            })
        _write_json(tmp_path / "apps" / "api" / "tsconfig.json", {
            "extends": "../../configs/tsconfig.39.json",
        })
        importer = _write_source(tmp_path / "apps" / "api" / "src" / "main.ts")

        result = TsconfigResolver(tmp_path).resolve_alias("@acme/shared", str(importer))
        assert result is not None
        assert Path(result) == target.resolve()


def test_build_and_update_link_imports_through_inherited_paths(tmp_path):
    """Full build, incremental update and rebuild all store the resolved file,
    not the raw alias, for an app that inherits ``paths`` (PR #1111)."""
    target = _write_source(
        tmp_path / "libs" / "shared" / "src" / "index.ts",
        "export function shared(): number { return 1; }\n",
    )
    _write_json(tmp_path / "tsconfig.base.json", {
        "compilerOptions": {"baseUrl": ".", "paths": _SHARED_ALIAS},
    })
    _write_json(tmp_path / "apps" / "api" / "tsconfig.json", {
        "extends": "../../tsconfig.base.json",
    })
    main = _write_source(
        tmp_path / "apps" / "api" / "src" / "main.ts",
        "import { shared } from '@acme/shared';\n"
        "export function apiMain(): number { return shared(); }\n",
    )
    root = str(tmp_path)
    graph_dir = tmp_path / ".code-review-graph"
    graph_dir.mkdir()

    def importers() -> set[str]:
        found = query_graph("importers_of", str(target), repo_root=root)
        assert found["status"] == "ok"
        return {row["file"] for row in found["results"]}

    def raw_alias_edges(store: GraphStore) -> int:
        row = store._conn.execute(
            "SELECT COUNT(*) FROM edges WHERE kind = 'IMPORTS_FROM' "
            "AND target_qualified = ?",
            ("@acme/shared",),
        ).fetchone()
        return int(row[0])

    with GraphStore(graph_dir / "graph.db") as store:
        assert full_build(tmp_path, store)["errors"] == []
        assert raw_alias_edges(store) == 0
    assert importers() == {main.as_posix()}

    extra = _write_source(
        tmp_path / "apps" / "api" / "src" / "extra.ts",
        "import { shared } from '@acme/shared';\n"
        "export function extra(): number { return shared() + 1; }\n",
    )
    with GraphStore(graph_dir / "graph.db") as store:
        updated = incremental_update(
            tmp_path, store, changed_files=["apps/api/src/extra.ts"],
        )
        assert updated["errors"] == []
        assert raw_alias_edges(store) == 0
    assert importers() == {main.as_posix(), extra.as_posix()}

    with GraphStore(graph_dir / "graph.db") as store:
        assert full_build(tmp_path, store)["errors"] == []
        assert raw_alias_edges(store) == 0
    assert importers() == {main.as_posix(), extra.as_posix()}


class TestExtendsAnchoringMatchesTsc:
    """More extends-chain shapes, each checked against tsc 5.9 with
    ``--traceResolution`` (PR #1111, issue #1110)."""

    def test_inherited_catch_all_paths_resolve_from_the_base(self, tmp_path):
        # TypeScript 6 deprecates ``baseUrl`` and 7 removes it; the suggested
        # replacement is a catch-all ``"*": ["./*"]`` in the root base config.
        target = _write_source(tmp_path / "libs" / "shared" / "src" / "index.ts")
        _write_json(tmp_path / "tsconfig.base.json", {
            "compilerOptions": {"paths": {"*": ["./*"]}},
        })
        _write_json(tmp_path / "apps" / "api" / "tsconfig.json", {
            "extends": "../../tsconfig.base.json",
        })
        importer = _write_source(tmp_path / "apps" / "api" / "src" / "main.ts")
        resolver = TsconfigResolver(tmp_path)

        assert resolver.resolve_alias("libs/shared/src", str(importer)) == str(
            target.resolve()
        )
        assert resolver.resolve_alias("react", str(importer)) is None

    def test_child_base_url_rebases_paths_the_base_declared_without_base_url(
        self, tmp_path,
    ):
        # A baseUrl anywhere in the chain beats the directory of the config
        # that declared ``paths``, even when that config set no baseUrl.
        _write_source(tmp_path / "libs" / "shared" / "index.ts")
        local = _write_source(
            tmp_path / "apps" / "api" / "src" / "libs" / "shared" / "index.ts",
        )
        _write_json(tmp_path / "tsconfig.base.json", {
            "compilerOptions": {"paths": {"@acme/shared": ["./libs/shared/index.ts"]}},
        })
        _write_json(tmp_path / "apps" / "api" / "tsconfig.json", {
            "extends": "../../tsconfig.base.json",
            "compilerOptions": {"baseUrl": "./src"},
        })
        importer = _write_source(tmp_path / "apps" / "api" / "src" / "main.ts")

        result = TsconfigResolver(tmp_path).resolve_alias("@acme/shared", str(importer))
        assert result == str(local.resolve())

    def test_two_bases_with_the_same_alias_stay_separate_in_one_resolver(
        self, tmp_path,
    ):
        root_target = _write_source(tmp_path / "libs" / "shared" / "src" / "index.ts")
        legacy_target = _write_source(tmp_path / "legacy" / "vendor" / "shared.ts")
        _write_json(tmp_path / "tsconfig.base.json", {
            "compilerOptions": {"baseUrl": ".", "paths": _SHARED_ALIAS},
        })
        _write_json(tmp_path / "legacy" / "tsconfig.base.json", {
            "compilerOptions": {
                "baseUrl": ".", "paths": {"@acme/shared": ["vendor/shared.ts"]},
            },
        })
        _write_json(tmp_path / "apps" / "api" / "tsconfig.json", {
            "extends": "../../tsconfig.base.json",
        })
        _write_json(tmp_path / "legacy" / "apps" / "old" / "tsconfig.json", {
            "extends": "../../tsconfig.base.json",
        })
        api = _write_source(tmp_path / "apps" / "api" / "src" / "main.ts")
        old = _write_source(tmp_path / "legacy" / "apps" / "old" / "src" / "main.ts")
        resolver = TsconfigResolver(tmp_path)

        for _ in range(2):
            assert resolver.resolve_alias("@acme/shared", str(api)) == str(
                root_target.resolve()
            )
            assert resolver.resolve_alias("@acme/shared", str(old)) == str(
                legacy_target.resolve()
            )

    @pytest.mark.parametrize("shared_options", [
        {"baseUrl": ".", "paths": {"@app/*": ["src/*"]}},
        {"paths": {"@app/*": ["./src/*"]}},
    ], ids=["baseUrl", "paths-only"])
    def test_symlinked_base_config_is_not_read(
        self, tmp_path, shared_options,
    ):
        # tsc anchors baseUrl/paths at the path it opened the extended config
        # through; it does not follow the symlink to the file's real directory.
        _write_json(tmp_path / "tools" / "tsconfig.shared.json", {
            "compilerOptions": shared_options,
        })
        _write_source(tmp_path / "tools" / "src" / "util.ts")  # beside the real file
        link = tmp_path / "apps" / "api" / "tsconfig.shared.json"
        link.parent.mkdir(parents=True)
        try:
            os.symlink(os.path.join("..", "..", "tools", "tsconfig.shared.json"), link)
        except (OSError, NotImplementedError):
            pytest.skip("symlinks are not available")
        _write_json(tmp_path / "apps" / "api" / "tsconfig.json", {
            "extends": "./tsconfig.shared.json",
        })
        util = _write_source(tmp_path / "apps" / "api" / "src" / "util.ts")
        importer = _write_source(tmp_path / "apps" / "api" / "src" / "main.ts")

        result = TsconfigResolver(tmp_path).resolve_alias("@app/util", str(importer))
        # The fork reads no config through a symlink (BD-2016), so the alias stays bare.
        assert result is None

    @pytest.mark.parametrize("shared_options", [
        {"baseUrl": "..", "paths": {"@app/*": ["src/*"]}},
        {"paths": {"@app/*": ["../src/*"]}},
    ], ids=["baseUrl", "paths-only"])
    def test_base_config_in_a_symlinked_directory_is_not_read(
        self, tmp_path, shared_options,
    ):
        # tsc normalizes ``..`` lexically, so it climbs out of the directory the
        # config was opened through (apps/api/shared), not out of the one the
        # symlink points to (tools/shared). Checked with tsc 5.9.3 and 6.0.3.
        _write_json(tmp_path / "tools" / "shared" / "tsconfig.json", {
            "compilerOptions": shared_options,
        })
        _write_source(tmp_path / "tools" / "src" / "util.ts")  # where ``..`` lands physically
        link = tmp_path / "apps" / "api" / "shared"
        link.parent.mkdir(parents=True)
        try:
            os.symlink(os.path.join("..", "..", "tools", "shared"), link, target_is_directory=True)
        except (OSError, NotImplementedError):
            pytest.skip("symlinks are not available")
        _write_json(tmp_path / "apps" / "api" / "tsconfig.json", {
            "extends": "./shared/tsconfig.json",
        })
        util = _write_source(tmp_path / "apps" / "api" / "src" / "util.ts")
        importer = _write_source(tmp_path / "apps" / "api" / "src" / "main.ts")

        result = TsconfigResolver(tmp_path).resolve_alias("@app/util", str(importer))
        # The fork reads no config through a symlink (BD-2016), so the alias stays bare.
        assert result is None

    def test_child_null_base_url_unsets_the_inherited_base_url(self, tmp_path):
        # tsc treats ``null`` in an extending config as "unset the inherited
        # value": paths then resolve against the config that declared them.
        _write_source(tmp_path / "base" / "foo.ts")  # where the inherited baseUrl points
        target = _write_source(tmp_path / "foo.ts")
        _write_json(tmp_path / "tsconfig.base.json", {
            "compilerOptions": {"baseUrl": "./base", "paths": {"@x/*": ["./*"]}},
        })
        _write_json(tmp_path / "apps" / "api" / "tsconfig.json", {
            "extends": "../../tsconfig.base.json",
            "compilerOptions": {"baseUrl": None},
        })
        importer = _write_source(tmp_path / "apps" / "api" / "src" / "main.ts")

        result = TsconfigResolver(tmp_path).resolve_alias("@x/foo", str(importer))
        assert result == str(target.resolve())

    def test_symlinked_configs_in_an_extends_chain_are_not_read(self, tmp_path):
        # Both links read the same file, but its ``../base.json`` means a different
        # file from each, so the chain is finite and reaches the root config.
        target = _write_source(tmp_path / "libs" / "shared" / "src" / "index.ts")
        _write_json(tmp_path / "base.json", {
            "compilerOptions": {"baseUrl": ".", "paths": _SHARED_ALIAS},
        })
        shared = _write_json(tmp_path / "tools" / "shared.json", {"extends": "../base.json"})
        (tmp_path / "one" / "two").mkdir(parents=True)
        try:
            os.symlink(shared, tmp_path / "one" / "two" / "base.json")
            os.symlink(shared, tmp_path / "one" / "base.json")
        except (OSError, NotImplementedError):
            pytest.skip("symlinks are not available")
        _write_json(tmp_path / "apps" / "tsconfig.json", {"extends": "../one/two/base.json"})
        importer = _write_source(tmp_path / "apps" / "main.ts")

        result = TsconfigResolver(tmp_path).resolve_alias("@acme/shared", str(importer))
        # The fork reads no config through a symlink (BD-2016), so the alias stays bare.
        assert result is None

    def test_a_symlink_that_loops_back_still_terminates(self, tmp_path):
        (tmp_path / "a").mkdir()
        try:
            os.symlink(".", tmp_path / "a" / "link", target_is_directory=True)
        except (OSError, NotImplementedError):
            pytest.skip("symlinks are not available")
        _write_json(tmp_path / "a" / "tsconfig.json", {
            "extends": "./link/tsconfig.json",
            "compilerOptions": {"paths": {"@x": ["./x.ts"]}},
        })
        local = _write_source(tmp_path / "a" / "x.ts")
        importer = _write_source(tmp_path / "a" / "main.ts")

        result = TsconfigResolver(tmp_path).resolve_alias("@x", str(importer))
        assert result == str(local.resolve())


class TestRepositoryContainment:
    @pytest.mark.parametrize("config_name", ["tsconfig.json", "jsconfig.json"])
    def test_config_swap_after_precheck_reads_verified_inode(
        self,
        tmp_path,
        monkeypatch,
        config_name,
    ):
        repo = tmp_path / "repo"
        outside = tmp_path / "outside"
        repo.mkdir()
        outside.mkdir()
        importer = repo / "app.ts"
        importer.write_text("import '@/secret'\n", encoding="utf-8")
        _write_config(repo, config_name, {"@/*": ["safe/*"]})
        external_config = outside / config_name
        _write_config(outside, config_name, {"@/*": ["evil/*"]})
        safe_target = repo / "safe" / "secret.ts"
        evil_target = repo / "evil" / "secret.ts"
        safe_target.parent.mkdir()
        evil_target.parent.mkdir()
        safe_target.write_text("export const safe = 1\n", encoding="utf-8")
        evil_target.write_text("export const evil = 1\n", encoding="utf-8")

        with monkeypatch.context() as context:
            state = _swap_after_path_precheck(
                repo / config_name,
                external_config,
                context,
                lstat_count=2,
            )
            result = TsconfigResolver(repo).resolve_alias("@/secret", str(importer))

        assert state["swapped"]
        assert result == str(safe_target)

    def test_extends_swap_after_precheck_reads_verified_inode(self, tmp_path, monkeypatch):
        repo = tmp_path / "repo"
        outside = tmp_path / "outside"
        repo.mkdir()
        outside.mkdir()
        importer = repo / "app.ts"
        importer.write_text("import '@/secret'\n", encoding="utf-8")
        (repo / "tsconfig.json").write_text(
            json.dumps({"extends": "./base.json", "compilerOptions": {}}),
            encoding="utf-8",
        )
        _write_config(repo, "base.json", {"@/*": ["safe/*"]})
        _write_config(outside, "base.json", {"@/*": ["evil/*"]})
        safe_target = repo / "safe" / "secret.ts"
        evil_target = repo / "evil" / "secret.ts"
        safe_target.parent.mkdir()
        evil_target.parent.mkdir()
        safe_target.write_text("export const safe = 1\n", encoding="utf-8")
        evil_target.write_text("export const evil = 1\n", encoding="utf-8")

        with monkeypatch.context() as context:
            state = _swap_after_path_precheck(
                repo / "base.json",
                outside / "base.json",
                context,
                lstat_count=2,
            )
            result = TsconfigResolver(repo).resolve_alias("@/secret", str(importer))

        assert state["swapped"]
        assert result == str(safe_target)

    def test_alias_swap_after_precheck_has_no_path_reprobe(self, tmp_path, monkeypatch):
        repo = tmp_path / "repo"
        outside = tmp_path / "outside"
        repo.mkdir()
        outside.mkdir()
        importer = repo / "app.ts"
        importer.write_text("import '@/secret'\n", encoding="utf-8")
        _write_config(repo, "tsconfig.json", {"@/*": ["src/*"]})
        target = repo / "src" / "secret.ts"
        target.parent.mkdir()
        target.write_text("export const safe = 1\n", encoding="utf-8")
        external_target = outside / "secret.ts"
        external_target.write_text("export const evil = 1\n", encoding="utf-8")
        original_is_file = Path.is_file

        with monkeypatch.context() as context:
            state = _swap_after_path_precheck(target, external_target, context, lstat_count=1)

            def guarded_is_file(path):
                assert not (Path(path) == target and state["swapped"]), (
                    "alias pathname was re-probed after verification"
                )
                return original_is_file(path)

            context.setattr(Path, "is_file", guarded_is_file)
            result = TsconfigResolver(repo).resolve_alias("@/secret", str(importer))

        assert state["swapped"]
        assert result == str(target)

    @pytest.mark.parametrize(
        "attack",
        ["file_path", "base_url", "paths", "extends", "symlink"],
    )
    def test_zero_external_os_access(self, tmp_path, monkeypatch, attack):
        repo = tmp_path / "repo"
        outside = tmp_path / "outside"
        repo.mkdir()
        outside.mkdir()
        importer = (outside if attack == "file_path" else repo) / "app.ts"
        importer.write_text("import '@/secret'\n", encoding="utf-8")
        outside_target = outside / "secret.ts"
        outside_target.write_text("export const secret = 1\n", encoding="utf-8")

        if attack == "file_path":
            _write_config(repo, "tsconfig.json", {"@/*": ["src/*"]})
        elif attack == "base_url":
            _write_config(repo, "tsconfig.json", {"@/*": ["*"]}, "../outside")
        elif attack == "paths":
            _write_config(repo, "tsconfig.json", {"@/*": ["../outside/*"]})
        elif attack == "extends":
            (outside / "base.json").write_text(
                json.dumps({"compilerOptions": {"paths": {"@/*": ["*"]}}}),
                encoding="utf-8",
            )
            (repo / "tsconfig.json").write_text(
                json.dumps({"extends": "../outside/base.json", "compilerOptions": {}}),
                encoding="utf-8",
            )
        else:
            _write_config(repo, "tsconfig.json", {"@/*": ["src/*"]})
            source_dir = repo / "src"
            source_dir.mkdir()
            (source_dir / "secret.ts").symlink_to(outside_target)

        resolver = TsconfigResolver(repo)
        with monkeypatch.context() as context:
            readlink_calls = _guard_external_os_access(repo, context)
            result = resolver.resolve_alias("@/secret", str(importer))

        assert result is None
        assert readlink_calls == []

    def test_missing_boundary_fails_closed(self, tmp_path):
        importer = tmp_path / "src" / "app.ts"
        importer.parent.mkdir()
        importer.write_text("import '@/target'\n", encoding="utf-8")
        _write_config(tmp_path, "tsconfig.json", {"@/*": ["src/*"]})
        target = tmp_path / "src" / "target.ts"
        target.write_text("export const target = 1\n", encoding="utf-8")

        assert TsconfigResolver().resolve_alias("@/target", str(importer)) is None

    def test_contained_alias_resolves(self, tmp_path):
        importer = tmp_path / "src" / "app.ts"
        importer.parent.mkdir()
        importer.write_text("import '@/target'\n", encoding="utf-8")
        _write_config(tmp_path, "tsconfig.json", {"@/*": ["src/*"]})
        target = tmp_path / "src" / "target.ts"
        target.write_text("export const target = 1\n", encoding="utf-8")

        result = TsconfigResolver(tmp_path).resolve_alias("@/target", str(importer))

        assert result == str(target.resolve())

    @pytest.mark.parametrize(
        ("tsconfig_base_url", "replacement"),
        [("../outside", "*"), (".", "../outside/*")],
    )
    def test_escaping_base_url_or_path_is_refused(
        self,
        tmp_path,
        tsconfig_base_url,
        replacement,
    ):
        repo = tmp_path / "repo"
        outside = tmp_path / "outside"
        repo.mkdir()
        outside.mkdir()
        importer = repo / "app.ts"
        importer.write_text("import '@escape/secret'\n", encoding="utf-8")
        (outside / "secret.ts").write_text("export const secret = 1\n", encoding="utf-8")
        _write_config(
            repo,
            "tsconfig.json",
            {"@escape/*": [replacement]},
            base_url=tsconfig_base_url,
        )

        result = TsconfigResolver(repo).resolve_alias("@escape/secret", str(importer))

        assert result is None

    def test_escaping_extends_is_refused(self, tmp_path):
        repo = tmp_path / "repo"
        repo.mkdir()
        outside_config = tmp_path / "outside.json"
        outside_config.write_text(
            json.dumps({"compilerOptions": {"paths": {"@/*": ["repo/src/*"]}}}),
            encoding="utf-8",
        )
        (repo / "tsconfig.json").write_text(
            json.dumps({"extends": "../outside.json", "compilerOptions": {}}),
            encoding="utf-8",
        )
        importer = repo / "app.ts"
        importer.write_text("import '@/target'\n", encoding="utf-8")
        target = repo / "src" / "target.ts"
        target.parent.mkdir()
        target.write_text("export const target = 1\n", encoding="utf-8")

        assert TsconfigResolver(repo).resolve_alias("@/target", str(importer)) is None

    def test_no_outside_filesystem_probe_occurs(self, tmp_path, monkeypatch):
        repo = tmp_path / "repo"
        outside = tmp_path / "outside"
        repo.mkdir()
        outside.mkdir()
        importer = repo / "app.ts"
        importer.write_text("import '@escape/secret'\n", encoding="utf-8")
        _write_config(repo, "tsconfig.json", {"@escape/*": ["../outside/*"]})
        original_is_file = Path.is_file
        original_is_dir = Path.is_dir
        original_read_text = Path.read_text

        def assert_contained(path, operation):
            resolved = path.resolve()
            assert resolved == repo or repo in resolved.parents, (
                f"{operation} probed outside repository: {resolved}"
            )

        def guarded_is_file(path):
            assert_contained(path, "is_file")
            return original_is_file(path)

        def guarded_is_dir(path):
            assert_contained(path, "is_dir")
            return original_is_dir(path)

        def guarded_read_text(path, *args, **kwargs):
            assert_contained(path, "read_text")
            return original_read_text(path, *args, **kwargs)

        with monkeypatch.context() as context:
            context.setattr(Path, "is_file", guarded_is_file)
            context.setattr(Path, "is_dir", guarded_is_dir)
            context.setattr(Path, "read_text", guarded_read_text)
            result = TsconfigResolver(repo).resolve_alias("@escape/secret", str(importer))

        assert result is None

    def test_no_outside_extends_probe_occurs(self, tmp_path, monkeypatch):
        repo = tmp_path / "repo"
        repo.mkdir()
        outside_config = tmp_path / "outside.json"
        outside_config.write_text(
            json.dumps({"compilerOptions": {"paths": {"@/*": ["src/*"]}}}),
            encoding="utf-8",
        )
        (repo / "tsconfig.json").write_text(
            json.dumps({"extends": "../outside.json", "compilerOptions": {}}),
            encoding="utf-8",
        )
        importer = repo / "app.ts"
        importer.write_text("import '@/target'\n", encoding="utf-8")
        original_is_file = Path.is_file
        original_read_text = Path.read_text

        def assert_contained(path, operation):
            resolved = path.resolve()
            assert resolved == repo or repo in resolved.parents, (
                f"{operation} probed outside repository: {resolved}"
            )

        def guarded_is_file(path):
            assert_contained(path, "is_file")
            return original_is_file(path)

        def guarded_read_text(path, *args, **kwargs):
            assert_contained(path, "read_text")
            return original_read_text(path, *args, **kwargs)

        with monkeypatch.context() as context:
            context.setattr(Path, "is_file", guarded_is_file)
            context.setattr(Path, "read_text", guarded_read_text)
            result = TsconfigResolver(repo).resolve_alias("@/target", str(importer))

        assert result is None

    def test_symlinked_alias_target_outside_repository_is_refused(self, tmp_path):
        repo = tmp_path / "repo"
        outside = tmp_path / "outside"
        repo.mkdir()
        outside.mkdir()
        importer = repo / "app.ts"
        importer.write_text("import '@/secret'\n", encoding="utf-8")
        _write_config(repo, "tsconfig.json", {"@/*": ["src/*"]})
        outside_target = outside / "secret.ts"
        outside_target.write_text("export const secret = 1\n", encoding="utf-8")
        source_dir = repo / "src"
        source_dir.mkdir()
        (source_dir / "secret.ts").symlink_to(outside_target)

        result = TsconfigResolver(repo).resolve_alias("@/secret", str(importer))

        assert result is None

    def test_code_parser_threads_repository_boundary(self, tmp_path):
        parser = CodeParser(repo_root=tmp_path)

        assert parser._tsconfig_resolver.repo_root == tmp_path.resolve()


class TestRepositoryContainmentOfInheritedAnchors:
    """The v2.4.0 anchors and baseUrl fallback stay inside the repository too."""

    @pytest.mark.parametrize("specifier", ["secret", "@/secret"])
    @pytest.mark.parametrize("options", [
        {"baseUrl": "../../outside"},
        {"baseUrl": "../../outside", "paths": {"@/*": ["*"]}},
    ])
    def test_inherited_base_url_outside_the_repository_is_refused(
        self, tmp_path, monkeypatch, options, specifier,
    ):
        repo = tmp_path / "repo"
        _write_source(tmp_path / "outside" / "secret.ts")
        _write_json(repo / "config" / "base.json", {"compilerOptions": options})
        _write_json(repo / "tsconfig.json", {"extends": "./config/base.json"})
        importer = _write_source(repo / "app.ts")
        resolver = TsconfigResolver(repo)

        with monkeypatch.context() as context:
            readlink_calls = _guard_external_os_access(repo, context)
            result = resolver.resolve_alias(specifier, str(importer))

        assert result is None
        assert readlink_calls == []

    def test_base_url_fallback_refuses_a_symlink_out_of_the_repository(self, tmp_path):
        repo = tmp_path / "repo"
        outside = _write_source(tmp_path / "outside" / "secret.ts")
        _write_json(repo / "tsconfig.json", {"compilerOptions": {"baseUrl": "."}})
        importer = _write_source(repo / "app.ts")
        (repo / "secret.ts").symlink_to(outside)
        (repo / "linked").symlink_to(outside.parent, target_is_directory=True)
        resolver = TsconfigResolver(repo)

        assert resolver.resolve_alias("secret", str(importer)) is None
        assert resolver.resolve_alias("linked/secret", str(importer)) is None

