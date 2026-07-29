"""
Configuration System for Unified Test Harness

Supports different frameworks and project structures.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Any


@dataclass
class FrameworkConfig:
    """Framework-specific configuration"""
    name: str
    test_framework: str  # 'pytest', 'unittest', 'nose', etc.
    source_patterns: List[str]  # Patterns to identify source files
    test_patterns: List[str]  # Patterns to identify test files
    import_prefix: str  # How to import modules (e.g., 'src.', 'modules.', '')
    test_import_prefix: str  # How to import in tests
    coverage_source: str  # What to pass to coverage tool
    test_command: List[str]  # Command to run tests
    coverage_command: List[str]  # Command to run coverage


@dataclass
class HarnessConfig:
    """Main configuration for the test harness"""
    
    # Project paths
    source_root: Path
    test_dir: Path
    output_dir: Path
    vector_db_path: Path
    
    # Framework configuration
    framework: FrameworkConfig
    
    # LLM configuration
    llm_enabled: bool = False
    llm_provider: str = "openai"  # 'openai', 'anthropic', 'local', etc.
    llm_api_key: Optional[str] = None
    llm_model: str = "gpt-4"
    
    # Coverage configuration
    coverage_threshold: float = 0.8
    coverage_minimum: float = 0.0
    
    # Generation configuration
    batch_size: int = 50
    max_tests_per_module: int = 100
    
    # Vector database configuration
    use_vector_db: bool = True
    embedding_model: str = "default"  # 'default', 'codebert', 'custom'
    
    # Test generation configuration
    generate_unit_tests: bool = True
    generate_integration_tests: bool = True
    generate_edge_cases: bool = True
    generate_error_tests: bool = True
    
    # Output configuration
    save_generated_tests: bool = True
    test_output_format: str = "pytest"  # 'pytest', 'unittest', 'raw'

    # Template engine configuration
    use_templates: bool = True
    template_quality_threshold: float = 0.6
    save_templates_path: Optional[Path] = None
    load_templates_path: Optional[Path] = None
    
    # Synthetic Data Export
    export_llm_data_path: Optional[Path] = None

    # Advanced options
    parallel_generation: bool = False
    similarity_threshold: float = 0.7
    # DSMIL/enterprise specific controls
    integration_targets: List[str] = field(default_factory=list)
    dependency_stubs: Dict[str, Any] = field(default_factory=dict)
    focus_paths: List[str] = field(default_factory=list)
    allow_network: bool = False
    allow_filesystem: bool = False
    random_seed: int = 1337
    pytest_addopts: List[str] = field(default_factory=lambda: ["-q"])
    
    @classmethod
    def create_default(cls, source_root: Path, test_dir: Path, output_dir: Path) -> 'HarnessConfig':
        """Create default configuration"""
        return cls(
            source_root=source_root,
            test_dir=test_dir,
            output_dir=output_dir,
            vector_db_path=output_dir / "vector_db",
            framework=FrameworkConfig(
                name="default",
                test_framework="pytest",
                source_patterns=["**/*.py"],
                test_patterns=["test_*.py", "*_test.py"],
                import_prefix="",
                test_import_prefix="",
                coverage_source=".",
                test_command=["pytest"],
                coverage_command=["pytest", "--cov", ".", "--cov-report=xml"],
            )
        )
    
    @classmethod
    def create_for_project(cls, source_root: Path, project_type: str = "standard", language: str = "python") -> 'HarnessConfig':
        """Create configuration for common project types
        
        Args:
            source_root: Root directory of the project
            project_type: Project structure type ("standard", "src_layout", "modules_layout", "c_project", "rust_project")
            language: Primary language ("python", "c", "rust")
        """
        test_dir = source_root / "tests"
        output_dir = source_root / "tests" / "harness_output"
        
        if language == "c" or project_type == "c_project":
            # C project structure
            framework = FrameworkConfig(
                name="c_project",
                test_framework="unity",  # Unity test framework
                source_patterns=["src/**/*.c", "src/**/*.h", "**/*.c", "**/*.h"],
                test_patterns=["tests/**/test_*.c", "tests/**/*_test.c"],
                import_prefix="",
                test_import_prefix="",
                coverage_source=".",
                test_command=["make", "test"],  # Assumes Makefile
                coverage_command=["make", "coverage"],  # Assumes Makefile with coverage target
            )
        elif language == "rust" or project_type == "rust_project":
            # Rust project structure
            framework = FrameworkConfig(
                name="rust_project",
                test_framework="cargo",
                source_patterns=["src/**/*.rs"],
                test_patterns=["tests/**/*.rs", "**/*test*.rs"],
                import_prefix="",
                test_import_prefix="",
                coverage_source="src",
                test_command=["cargo", "test"],
                coverage_command=["cargo", "tarpaulin", "--out", "Xml"],
            )
        elif project_type == "src_layout":
            # src/ structure (Python)
            framework = FrameworkConfig(
                name="src_layout",
                test_framework="pytest",
                source_patterns=["src/**/*.py"],
                test_patterns=["tests/**/test_*.py"],
                import_prefix="src.",
                test_import_prefix="src.",
                coverage_source="src",
                test_command=["pytest", "tests"],
                coverage_command=["pytest", "tests", "--cov=src", "--cov-report=xml"],
            )
        elif project_type == "modules_layout":
            # modules/ structure (Python)
            framework = FrameworkConfig(
                name="modules_layout",
                test_framework="pytest",
                source_patterns=["modules/**/*.py"],
                test_patterns=["tests/**/test_*.py"],
                import_prefix="modules.",
                test_import_prefix="modules.",
                coverage_source="modules",
                test_command=["pytest", "tests"],
                coverage_command=["pytest", "tests", "--cov=modules", "--cov-report=xml"],
            )
        elif project_type == "dsmil_system":
            # DSMILSystem layout (Python-first with adapters/entrypoints)
            framework = FrameworkConfig(
                name="dsmil_system",
                test_framework="pytest",
                source_patterns=[
                    "ai/**/*.py",
                    "adapters/**/*.py",
                    "entrypoints/*.py",
                    "toolchains/dsmilkitwebframe/**/*.py",
                    "toolchains/dsmilkitwebframe/*.py",
                ],
                test_patterns=["tests/**/test_*.py", "tests/**/*_test.py"],
                import_prefix="",
                test_import_prefix="",
                coverage_source=".",
                test_command=["pytest", "tests"],
                coverage_command=[
                    "pytest",
                    "tests",
                    "--maxfail=1",
                    "--disable-warnings",
                    "--cov=ai",
                    "--cov=adapters",
                    "--cov=entrypoints",
                    "--cov-report=xml",
                ],
            )
            # Point defaults to DSMIL tests/output locations
            test_dir = source_root / "tests"
            output_dir = test_dir / "harness_output"
        else:
            # Standard flat structure (Python)
            framework = FrameworkConfig(
                name="standard",
                test_framework="pytest",
                source_patterns=["**/*.py"],
                test_patterns=["test_*.py", "*_test.py"],
                import_prefix="",
                test_import_prefix="",
                coverage_source=".",
                test_command=["pytest"],
                coverage_command=["pytest", "--cov", ".", "--cov-report=xml"],
            )
        
        return cls(
            source_root=source_root,
            test_dir=test_dir,
            output_dir=output_dir,
            vector_db_path=output_dir / "vector_db",
            framework=framework,
            integration_targets=[
                "entrypoints.rce",
                "entrypoints.scan",
                "entrypoints.wifi",
                "adapters.hdais",
            ] if project_type == "dsmil_system" else [],
            focus_paths=[
                "entrypoints",
                "ai",
                "adapters",
                "toolchains/dsmilkitwebframe",
            ] if project_type == "dsmil_system" else [],
        )
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            'source_root': str(self.source_root),
            'test_dir': str(self.test_dir),
            'output_dir': str(self.output_dir),
            'vector_db_path': str(self.vector_db_path),
            'framework': {
                'name': self.framework.name,
                'test_framework': self.framework.test_framework,
                'source_patterns': self.framework.source_patterns,
                'test_patterns': self.framework.test_patterns,
                'import_prefix': self.framework.import_prefix,
                'test_import_prefix': self.framework.test_import_prefix,
                'coverage_source': self.framework.coverage_source,
                'test_command': self.framework.test_command,
                'coverage_command': self.framework.coverage_command,
            },
            'llm_enabled': self.llm_enabled,
            'llm_provider': self.llm_provider,
            'llm_model': self.llm_model,
            'export_llm_data_path': str(self.export_llm_data_path) if self.export_llm_data_path else None,
            'coverage_threshold': self.coverage_threshold,
            'batch_size': self.batch_size,
            'max_tests_per_module': self.max_tests_per_module,
            'generate_unit_tests': self.generate_unit_tests,
            'generate_integration_tests': self.generate_integration_tests,
            'generate_edge_cases': self.generate_edge_cases,
            'generate_error_tests': self.generate_error_tests,
            'integration_targets': self.integration_targets,
            'dependency_stubs': self.dependency_stubs,
            'focus_paths': self.focus_paths,
            'allow_network': self.allow_network,
            'allow_filesystem': self.allow_filesystem,
            'random_seed': self.random_seed,
            'pytest_addopts': self.pytest_addopts,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'HarnessConfig':
        """Create from dictionary"""
        framework_data = data['framework']
        framework = FrameworkConfig(
            name=framework_data['name'],
            test_framework=framework_data['test_framework'],
            source_patterns=framework_data['source_patterns'],
            test_patterns=framework_data['test_patterns'],
            import_prefix=framework_data['import_prefix'],
            test_import_prefix=framework_data['test_import_prefix'],
            coverage_source=framework_data['coverage_source'],
            test_command=framework_data['test_command'],
            coverage_command=framework_data['coverage_command'],
        )
        
        return cls(
            source_root=Path(data['source_root']),
            test_dir=Path(data['test_dir']),
            output_dir=Path(data['output_dir']),
            vector_db_path=Path(data['vector_db_path']),
            framework=framework,
            llm_enabled=data.get('llm_enabled', False),
            llm_provider=data.get('llm_provider', 'openai'),
            llm_model=data.get('llm_model', 'gpt-4'),
            export_llm_data_path=Path(data['export_llm_data_path']) if data.get('export_llm_data_path') else None,
            coverage_threshold=data.get('coverage_threshold', 0.8),
            batch_size=data.get('batch_size', 50),
            max_tests_per_module=data.get('max_tests_per_module', 100),
            generate_unit_tests=data.get('generate_unit_tests', True),
            generate_integration_tests=data.get('generate_integration_tests', True),
            generate_edge_cases=data.get('generate_edge_cases', True),
            generate_error_tests=data.get('generate_error_tests', True),
            integration_targets=data.get('integration_targets', []),
            dependency_stubs=data.get('dependency_stubs', {}),
            focus_paths=data.get('focus_paths', []),
            allow_network=data.get('allow_network', False),
            allow_filesystem=data.get('allow_filesystem', False),
            random_seed=data.get('random_seed', 1337),
            pytest_addopts=data.get('pytest_addopts', ["-q"]),
        )
