#!/usr/bin/env python
# -*- coding: utf-8 -*-

# Built-in imports
import ast
import importlib
import inspect
import logging
import os
import re
import subprocess
import sys
import tempfile
import textwrap
import typing
import unittest
import warnings
from unittest import mock

# 3rd party imports
import numpy as np
from scipy import constants

# Local imports
import pyrfu
from pyrfu._core import deprecation as _deprecation
from pyrfu._core import user_config as _user_config
from pyrfu._core.frames import (
    _check_frame_is,
    _check_frames,
    _frame_attrs,
    _frame_code,
)
from pyrfu._core.species import (
    _MASS_RATIOS,
    _is_electron,
    _species_charge,
    _species_mass,
)


class PackageLoggerTestCase(unittest.TestCase):
    """Tests of the logger of pyrfu."""

    def test_logger_handler_once(self):
        """The handler of the pyrfu logger is added once, not again when the
        package is imported again (reload); the root logger is not
        configured."""
        logger = logging.getLogger("pyrfu")
        handlers = list(logger.handlers)
        root_handlers = list(logging.getLogger().handlers)

        importlib.reload(pyrfu)

        self.assertListEqual(logger.handlers, handlers)
        self.assertListEqual(logging.getLogger().handlers, root_handlers)


class DeprecationTestCase(unittest.TestCase):
    """Tests of the deprecation helpers of pyrfu._core.deprecation."""

    def assert_no_warning(self, func, *args, **kwargs):
        """Call func without any warning, and return its result."""
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            result = func(*args, **kwargs)
        self.assertListEqual(record, [])
        return result

    def test_warn_deprecated(self):
        """FutureWarning with the versions, the alternative and the reason, pointing at
        the caller of the deprecated function."""

        def old():
            _deprecation.warn_deprecated(
                "old", "2.6.0", "3.0.0", "new", "It is wrong for x."
            )

        with self.assertWarns(FutureWarning) as ctx:
            old()

        self.assertEqual(
            str(ctx.warning),
            "old is deprecated since pyrfu 2.6.0 and will be removed in pyrfu "
            "3.0.0; use new instead. It is wrong for x.",
        )
        self.assertEqual(ctx.filename, __file__)

        with self.assertWarnsRegex(FutureWarning, r"pyrfu 3\.0\.0\.$"):
            _deprecation.warn_deprecated("old", "2.6.0", "3.0.0")

    def test_warn_deprecated_top(self):
        """A stack level above the top of the stack: the outermost frame."""
        with self.assertWarns(FutureWarning) as ctx:
            _deprecation.warn_deprecated("old", "2.6.0", "3.0.0", stacklevel=10_000)

        self.assertNotEqual(ctx.filename, __file__)

    def test_deprecated(self):
        """A deprecated function warns at each call and keeps its name and
        docstring."""

        @_deprecation.deprecated("2.6.0", "3.0.0", "pyrfu.mms.reduce")
        def vdf_old(x, y=1):
            """Docstring."""
            return x + y

        with self.assertWarnsRegex(FutureWarning, "^vdf_old is deprecated") as ctx:
            self.assertEqual(vdf_old(1, y=2), 3)

        self.assertIn("use pyrfu.mms.reduce instead", str(ctx.warning))
        self.assertEqual(ctx.filename, __file__)
        self.assertEqual(vdf_old.__name__, "vdf_old")
        self.assertEqual(vdf_old.__doc__, "Docstring.")

    def test_deprecated_kwarg_renamed(self):
        """The value of the old name is passed as the new one; both: TypeError."""

        @_deprecation.deprecated_kwarg("fhz", "2.6.0", "3.0.0", new="f_s")
        def lowpass(x, f_s=None):
            return x, f_s

        self.assertTupleEqual(self.assert_no_warning(lowpass, 1, f_s=2), (1, 2))
        self.assertTupleEqual(self.assert_no_warning(lowpass, 1, 2), (1, 2))

        with self.assertWarnsRegex(FutureWarning, "argument 'fhz' of lowpass") as ctx:
            self.assertTupleEqual(lowpass(1, fhz=2), (1, 2))

        self.assertIn("use 'f_s' instead", str(ctx.warning))
        self.assertEqual(ctx.filename, __file__)

        with self.assertWarns(FutureWarning):
            with self.assertRaisesRegex(TypeError, "give 'f_s' only"):
                lowpass(1, fhz=2, f_s=3)

    def test_deprecated_kwarg_kept(self):
        """A deprecated parameter, by keyword or position, passed unchanged."""

        @_deprecation.deprecated_kwarg("bin_size", "2.6.0", "3.0.0")
        def spin_avg(pad, sectors, bin_size=None):
            return pad, sectors, bin_size

        self.assertTupleEqual(self.assert_no_warning(spin_avg, 1, 2), (1, 2, None))

        for args, kwargs in [((1, 2, 3), {}), ((1, 2), {"bin_size": 3})]:
            with self.assertWarnsRegex(FutureWarning, "'bin_size' of spin_avg") as ctx:
                self.assertTupleEqual(spin_avg(*args, **kwargs), (1, 2, 3))
            self.assertEqual(ctx.filename, __file__)

    def test_deprecated_kwarg_stacked(self):
        """Two deprecated arguments: each warning points at the caller."""

        @_deprecation.deprecated_kwarg("data_path", "2.5.0", "3.0.0")
        @_deprecation.deprecated_kwarg("download", "2.5.0", "3.0.0")
        def load(tint, data_path=None, download=None):
            return tint, data_path, download

        for name in ["data_path", "download"]:
            with self.assertWarnsRegex(FutureWarning, f"'{name}' of load") as ctx:
                load(1, **{name: 2})
            self.assertEqual(ctx.filename, __file__)

        # A renamed argument below another deprecated one
        @_deprecation.deprecated_kwarg("download", "2.5.0", "3.0.0")
        @_deprecation.deprecated_kwarg("path", "2.6.6", "3.0.0", new="data_path")
        def load_renamed(tint, data_path=None, download=None):
            return tint, data_path, download

        with self.assertWarnsRegex(FutureWarning, "'path' of load_renamed"):
            self.assertEqual(load_renamed(1, path=2), (1, 2, None))

        with self.assertWarnsRegex(FutureWarning, "'download' of load_renamed"):
            self.assertEqual(load_renamed(1, 2, 3), (1, 2, 3))

    def test_deprecated_kwarg_names(self):
        """Arguments that are not parameters of the function."""

        def func(x, f_s=None):
            return x, f_s

        with self.assertRaisesRegex(ValueError, "no argument 'fhz'"):
            _deprecation.deprecated_kwarg("fhz", "2.6.0", "3.0.0")(func)

        with self.assertRaisesRegex(ValueError, "no argument 'f_c'"):
            _deprecation.deprecated_kwarg("fhz", "2.6.0", "3.0.0", new="f_c")(func)

    def test_deprecated_alias(self):
        """A function under its former name warns and calls the function."""

        def reduce(x):
            """Reduce."""
            return 2 * x

        vdf_reduce = _deprecation.deprecated_alias(
            reduce, "vdf_reduce", "2.6.0", "3.0.0"
        )

        with self.assertWarnsRegex(FutureWarning, "^vdf_reduce is deprecated") as ctx:
            self.assertEqual(vdf_reduce(2), 4)

        self.assertIn("use reduce instead", str(ctx.warning))
        self.assertEqual(ctx.filename, __file__)
        self.assertEqual(vdf_reduce.__name__, "vdf_reduce")
        self.assertEqual(vdf_reduce.__doc__, "Reduce.")
        self.assertEqual(reduce.__name__, "reduce")


class FramesTestCase(unittest.TestCase):
    """Tests of the coordinate-system checks of pyrfu._core.frames."""

    @staticmethod
    def _vector(frame):
        attrs = {}
        if frame is not None:
            attrs["COORDINATE_SYSTEM"] = frame
        time = np.array(["2019-01-01T00:00:00"], dtype="datetime64[ns]")
        return pyrfu.pyrf.ts_vec_xyz(time, np.zeros((1, 3)), attrs)

    def test_frame_code(self):
        """The label before ">", lower case; the despun frames as one."""
        self.assertEqual(_frame_code("GSE>Geocentric Solar Ecliptic"), "gse")
        self.assertEqual(_frame_code(" gsm "), "gsm")
        for frame in ["DSL", "DMPA>Despun Major Principal Axis", "dbcs"]:
            self.assertEqual(_frame_code(frame), "despun")

    def test_check_frames(self):
        """The first label of the inputs in one frame, None without labels;
        the inputs without a label (or attributes) not checked; ValueError
        naming the two inputs in different frames, items of lists by index."""
        r_mms = [self._vector("GSE>Geocentric Solar Ecliptic")] * 4
        b_mms = [self._vector(None), self._vector("gse"), np.zeros(3)]

        frame = _check_frames({"b_mms": b_mms, "r_mms": r_mms})
        self.assertEqual(frame, "gse")
        self.assertIsNone(_check_frames({"a": self._vector(None), "b": np.zeros(3)}))
        self.assertEqual(
            _check_frames({"e": self._vector("DSL"), "b": self._vector("DMPA")}), "DSL"
        )

        b_mms[1] = self._vector("GSM")
        with self.assertRaisesRegex(
            ValueError,
            r"b_mms\[1\] \(GSM\) and r_mms\[0\] \(GSE>Geocentric Solar "
            r"Ecliptic\) must be in the same coordinate system",
        ):
            _check_frames({"b_mms": b_mms, "r_mms": r_mms})

    def test_check_frame_is(self):
        """An input in one of the expected coordinate systems (or without
        one) accepted, another refused."""
        _check_frame_is(self._vector("DMPA"), ["despun"], "inp")
        _check_frame_is(self._vector(None), ["despun"], "inp")
        _check_frame_is(np.zeros(3), ["gse"], "inp")

        with self.assertRaisesRegex(ValueError, "inp must be in gse or gsm"):
            _check_frame_is(self._vector("DSL"), ["gse", "gsm"], "inp")

    def test_frame_attrs(self):
        """The attributes of an output in a coordinate system, none for None."""
        self.assertDictEqual(_frame_attrs("GSE"), {"COORDINATE_SYSTEM": "GSE"})
        self.assertDictEqual(_frame_attrs(None), {})


class SpeciesTestCase(unittest.TestCase):
    """Tests of the species table of pyrfu._core.species."""

    def test_species_masses_charges(self):
        """Masses in kg and charges in elementary charges, by name."""
        self.assertEqual(_species_mass("Electrons"), constants.m_e)
        self.assertEqual(_species_mass("ions"), constants.m_p)
        self.assertAlmostEqual(_MASS_RATIOS["alphas"], 3.9726, places=4)
        self.assertAlmostEqual(_MASS_RATIOS["oxygen+"], 15.879, places=3)
        self.assertEqual(_species_charge("helium++"), 2.0)
        self.assertEqual(_species_charge("oxygen+"), 1.0)
        self.assertEqual(_species_charge("e"), -1.0)
        self.assertTrue(_is_electron("electron"))
        self.assertFalse(_is_electron("ions"))

        with self.assertRaisesRegex(ValueError, "Invalid species"):
            _species_mass("bazinga")


class UserConfigTestCase(unittest.TestCase):
    """Tests of the user configuration files."""

    def test_user_config_path(self):
        """Copied from the package configuration the first time, then kept;
        the package configuration if the user directory cannot be written."""
        with tempfile.TemporaryDirectory() as root:
            package_cfg = os.path.join(root, "package.json")
            with open(package_cfg, "w", encoding="utf-8") as file:
                file.write('{"a": 1}')

            user_dir = os.path.join(root, "user")
            with mock.patch.object(
                _user_config.platformdirs, "user_config_dir", return_value=user_dir
            ):
                with mock.patch.object(
                    _user_config.shutil, "copyfile", side_effect=OSError("read-only")
                ):
                    path = _user_config.user_config_path("c.json", package_cfg)
                self.assertEqual(path, package_cfg)

                path = _user_config.user_config_path("c.json", package_cfg)
                self.assertEqual(path, os.path.join(user_dir, "c.json"))
                with open(path, encoding="utf-8") as file:
                    self.assertEqual(file.read(), '{"a": 1}')

    def test_write_config_not_in_package(self):
        """The configuration files of the package (read when the user
        directory cannot be written) are never written: PermissionError and
        no file, e.g. no local path or user name in a git checkout."""
        path = os.path.join(os.path.dirname(_user_config.__file__), "_c.json")

        def remove():
            if os.path.exists(path):
                os.remove(path)

        self.addCleanup(remove)

        with self.assertRaisesRegex(PermissionError, "configuration of the pyrfu"):
            _user_config.write_config(path, {"local": "x"})
        self.assertFalse(os.path.exists(path))

    def test_display_path(self):
        """The home directory written ~ in the paths of the messages, and only
        a whole directory of it."""
        home = os.path.join(os.sep + "home", "user")

        def expanduser(path):
            # A leading ~ only, as os.path.expanduser (the Windows short
            # names of the temporary directories, e.g. RUNNER~1, have one)
            if path == "~" or path.startswith(("~/", "~" + os.sep)):
                return home + path[1:]
            return path

        with mock.patch.object(
            _user_config.os.path, "expanduser", side_effect=expanduser
        ):
            for path, expected in [
                (
                    os.path.join(home, "pyrfu", "c.json"),
                    os.path.join("~", "pyrfu", "c.json"),
                ),
                (home, "~"),
                (home + "2", home + "2"),
                (
                    os.path.join(os.sep + "data", "mms"),
                    os.path.join(os.sep + "data", "mms"),
                ),
            ]:
                with self.subTest(path=path):
                    self.assertEqual(_user_config.display_path(path), expected)

    def test_local_data_dir(self):
        """The local data directory of the MAVEN and SolO configurations: set
        after the check of the path (no file for a wrong path), at once (a
        failed write leaves the previous file)."""
        with tempfile.TemporaryDirectory() as root:
            path = os.path.join(root, "c.json")
            config_path = mock.Mock(return_value=path)
            with self.assertRaises(FileNotFoundError):
                _user_config.set_local_data_dir(config_path, os.path.join(root, "x"))
            config_path.assert_not_called()

            with open(path, "w", encoding="utf-8") as file:
                file.write('{"local_data_dir": "."}')
            _user_config.set_local_data_dir(config_path, root)
            self.assertEqual(_user_config.local_data_dir(path), os.path.normpath(root))

            with mock.patch.object(_user_config.os, "replace", side_effect=OSError):
                with self.assertRaises(OSError):
                    _user_config.set_local_data_dir(config_path, root + os.sep)
            self.assertEqual(_user_config.local_data_dir(path), os.path.normpath(root))
            self.assertListEqual(os.listdir(root), ["c.json"])


class ImportSideEffectsTestCase(unittest.TestCase):
    """What import pyrfu does."""

    def test_import_writes_no_file_and_loads_no_boto3(self):
        """import pyrfu creates no file in the user directory and does not
        load boto3 (about 0.45 s): the MMS configuration file is created on
        the first use of pyrfu.mms.MMS_CFG_PATH, boto3 when S3 is listed."""
        code = textwrap.dedent("""
            import os, sys, tempfile
            from unittest import mock
            import platformdirs

            config_dir = tempfile.mkdtemp()
            with mock.patch.object(
                platformdirs, "user_config_dir", return_value=config_dir
            ):
                import pyrfu
                assert os.listdir(config_dir) == [], os.listdir(config_dir)
                assert "boto3" not in sys.modules
                from pyrfu.mms import MMS_CFG_PATH
                assert MMS_CFG_PATH == os.path.join(config_dir, "mms_config.json")
                assert os.listdir(config_dir) == ["mms_config.json"]
            """)
        root = os.path.dirname(os.path.dirname(os.path.abspath(pyrfu.__file__)))
        env = {**os.environ, "PYTHONPATH": root}
        result = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_mms_cfg_path_on_first_use(self):
        """MMS_CFG_PATH is not a module constant: the module
        __getattr__ of pyrfu.mms and pyrfu.mms.db_init computes it."""
        db_init = importlib.import_module("pyrfu.mms.db_init")

        # Without the test configuration of conftest (MMS_CFG_PATH set on the
        # module, so that the tests do not use the user's)
        test_path = vars(db_init).pop("MMS_CFG_PATH", None)

        try:
            self.assertNotIn("MMS_CFG_PATH", vars(db_init))
            self.assertEqual(pyrfu.mms.MMS_CFG_PATH, db_init.MMS_CFG_PATH)
            self.assertTrue(os.path.isfile(pyrfu.mms.MMS_CFG_PATH))
        finally:
            if test_path is not None:
                setattr(db_init, "MMS_CFG_PATH", test_path)

        for module in [pyrfu.mms, db_init]:
            with self.assertRaises(AttributeError):
                getattr(module, "no_such_name")


class LiteralFlagsTestCase(unittest.TestCase):
    """The Literal annotations of the closed sets of flags."""

    def test_literals_match_docstrings(self):
        """The values of each Literal parameter of the public functions are
        those of the set in its docstring ("name : {...}"), so that the two
        don't drift apart."""
        n_literals = 0

        for sub in pyrfu.__all__:
            module = getattr(pyrfu, sub)

            for name in getattr(module, "__all__", []):
                func = getattr(module, name)

                if not inspect.isfunction(func):
                    continue

                hints = typing.get_type_hints(func)
                doc = inspect.getdoc(func) or ""

                for param, hint in hints.items():
                    values = [
                        v
                        for arg in typing.get_args(hint) or (hint,)
                        if typing.get_origin(arg) is typing.Literal
                        for v in typing.get_args(arg)
                    ]
                    if typing.get_origin(hint) is typing.Literal:
                        values = list(typing.get_args(hint))

                    if not values:
                        continue

                    n_literals += 1
                    # "param : {...}", also in a group "a, param : {...}"
                    names = rf"(?:[a-z_0-9, ]+, )?{param}(?:, [a-z_0-9, ]+)?"
                    match = re.search(rf"^\s*{names} : \{{([^}}]*)\}}", doc, re.M)
                    with self.subTest(func=f"{sub}.{name}", param=param):
                        self.assertIsNotNone(match)
                        documented = ast.literal_eval(
                            "[" + " ".join(match.group(1).split()) + "]"
                        )
                        self.assertEqual(
                            set(values), {v for v in documented if v is not None}
                        )

        # The flags annotated in 2.5.14 (38 parameters)
        self.assertGreaterEqual(n_literals, 38)


class DataSourceDefaultsTestCase(unittest.TestCase):
    """The data_path and source arguments of the public routines."""

    def test_default_none(self):
        """None, the path and resource of the configuration (as "" and
        "default", still accepted), in all the routines alike."""
        n_params = 0

        for sub in pyrfu.__all__:
            module = getattr(pyrfu, sub)

            for name in getattr(module, "__all__", []):
                func = getattr(module, name)

                if not inspect.isfunction(func):
                    continue

                for param in inspect.signature(func).parameters.values():
                    if param.name in ["data_path", "source"]:
                        n_params += 1
                        with self.subTest(func=f"{sub}.{name}", param=param.name):
                            self.assertIsNone(param.default)

        self.assertGreaterEqual(n_params, 30)


class SubPackageNamesTestCase(unittest.TestCase):
    """The names of the sub-packages: written twice by hand, in the imports of
    their __init__.py and in __all__."""

    def test_imports_and_all_agree(self):
        """Each name imported from the sub-package's own modules, or defined
        in its __init__.py, is in __all__, and each name of __all__ exists
        (also through a module __getattr__, as MMS_CFG_PATH)."""
        for sub in pyrfu.__all__:
            module = getattr(pyrfu, sub)
            path = module.__file__

            # The sub-packages (pyrfu.constants is a module)
            if os.path.basename(path) != "__init__.py":
                continue

            with open(path, encoding="utf-8") as file:
                tree = ast.parse(file.read())

            names = set()

            for node in tree.body:
                if isinstance(node, ast.ImportFrom) and node.level == 1:
                    names |= {a.asname or a.name for a in node.names}
                elif isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                    names.add(node.name)

            public = {n for n in names if not n.startswith("_")}

            with self.subTest(sub=sub):
                self.assertLessEqual(public, set(module.__all__))

                for name in module.__all__:
                    self.assertTrue(hasattr(module, name), name)

                # In alphabetical order, whatever the case (as the API docs)
                self.assertListEqual(
                    list(module.__all__), sorted(module.__all__, key=str.lower)
                )


if __name__ == "__main__":
    unittest.main()
