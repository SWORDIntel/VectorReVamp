"""Offline checks for generated plugin modules."""
import inspect
import tempfile
import unittest
from pathlib import Path

from unified_test_harness import plugin_system as plugins


class PluginTemplateTests(unittest.TestCase):
    def load(self, kind, plugin_id, name, *support):
        args = (kind, plugin_id, name, *support)
        source = plugins.create_plugin_template(*args)
        self.assertEqual(source, plugins.create_plugin_template(*args))
        compile(source, 'example.py', 'exec')
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'example.py'
            path.write_text(source, encoding='utf-8')
            registry = plugins.PluginRegistry()
            loader = plugins.PluginLoader(registry)
            loader.add_plugin_directory(path.parent)
            self.assertEqual(loader.discover_plugins(), [path])
            self.assertTrue(loader.load_plugin(path))
            plugin = registry.get_plugin(plugin_id)
            self.assertIsNotNone(plugin)
            self.assertEqual(plugin.metadata.plugin_type, kind)
            self.assertEqual(plugin.metadata.name, name)
            self.assertFalse(any(vars(plugin.capabilities).values()))
            return plugin

    def test_contracts(self):
        expected = {
            'check_tool_availability': False, 'detect_framework': None, 'analyze_domain': '',
            'extract_functions': [], 'generate_language_specific_tests': [],
            'generate_domain_tests': [], 'generate_framework_tests': [],
        }
        for kind, base in [('language', plugins.LanguagePlugin),
                           ('framework', plugins.FrameworkPlugin),
                           ('domain', plugins.DomainPlugin), ('tool', plugins.ToolPlugin)]:
            with self.subTest(kind=kind):
                plugin = self.load(kind, 'demo', 'Demo')
                self.assertIsInstance(plugin, base)
                for method in base.__abstractmethods__:
                    contract = inspect.signature(getattr(base, method))
                    self.assertEqual(inspect.signature(getattr(type(plugin), method)), contract)
                    args = [None] * (len(contract.parameters) - 1)
                    self.assertEqual(getattr(plugin, method)(*args), expected.get(method, {}))

    def test_metadata_round_trip(self):
        text = '"""\n\x00\'\\{example} café'
        for plugin_id in ('', '42-.' + text, 'x' * 3000, 'class'):
            with self.subTest(plugin_id=plugin_id):
                plugin = self.load(text, plugin_id, text, [text], [text], [text])
                self.assertTrue(type(plugin).__name__.isidentifier())
                self.assertEqual(plugin.metadata.supported_languages, [text])
                self.assertEqual(plugin.metadata.supported_frameworks, [text])
                self.assertEqual(plugin.metadata.supported_domains, [text])

    def test_reject_non_plain_metadata(self):
        class Custom(str):
            def __repr__(self):
                raise AssertionError('must not render custom objects')

        for args in [(Custom(), 'id', 'name'), ('tool', Custom(), 'name'),
                     ('tool', 'id', Custom()), ('tool', 'id', 'name', [Custom()]),
                     ('tool', 'id', 'name', 'python')]:
            with self.assertRaises(TypeError):
                plugins.create_plugin_template(*args)
