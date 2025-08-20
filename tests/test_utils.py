import os
import yaml
import pytest
from src import utils

# --- Fixtures ---

@pytest.fixture(scope="module")
def temp_test_dir(tmpdir_factory):
    """Create a temporary directory for test artifacts."""
    return tmpdir_factory.mktemp("test_utils")

@pytest.fixture(scope="module")
def dummy_config_path(temp_test_dir):
    """Create a dummy YAML config file for testing."""
    config_data = {
        'project_name': 'BERTopic_Testing',
        'version': 1.0,
        'parameters': {
            'model': 'all-MiniLM-L6-v2',
            'min_topic_size': 15
        }
    }
    config_file = temp_test_dir.join("dummy_config.yaml")
    with open(config_file, 'w') as f:
        yaml.dump(config_data, f)
    return str(config_file)

# --- Tests for load_config ---

def test_load_config_success(dummy_config_path):
    """
    Tests that load_config successfully loads a valid YAML file.
    """
    config = utils.load_config(dummy_config_path)
    assert config is not None
    assert isinstance(config, dict)
    assert config['project_name'] == 'BERTopic_Testing'
    assert config['parameters']['min_topic_size'] == 15

def test_load_config_file_not_found():
    """
    Tests that load_config raises FileNotFoundError for a non-existent file.
    """
    with pytest.raises(FileNotFoundError):
        utils.load_config("non_existent_file.yaml")

def test_load_config_invalid_yaml(temp_test_dir):
    """
    Tests that load_config raises YAMLError for a malformed file.
    """
    invalid_yaml_path = temp_test_dir.join("invalid.yaml")
    with open(invalid_yaml_path, 'w') as f:
        f.write("key: value: another_value") # Invalid YAML syntax

    with pytest.raises(yaml.YAMLError):
        utils.load_config(str(invalid_yaml_path))

def test_load_config_empty_yaml(temp_test_dir):
    """
    Tests that load_config handles an empty YAML file gracefully.
    """
    empty_yaml_path = temp_test_dir.join("empty.yaml")
    with open(empty_yaml_path, 'w') as f:
        f.write("")

    config = utils.load_config(str(empty_yaml_path))
    assert config == {} # Should return an empty dictionary

# --- Tests for save_config_log ---

def test_save_config_log_yaml(temp_test_dir):
    """
    Tests saving a configuration log in YAML format.
    """
    config_to_save = {'run_name': 'test_run_1', 'param1': 'value1'}
    output_path = temp_test_dir.join("config_log.yaml")

    utils.save_config_log(config_to_save, str(output_path), format='yaml')

    assert os.path.exists(output_path)

    # Verify content
    loaded_config = utils.load_config(str(output_path))
    assert loaded_config == config_to_save

def test_save_config_log_json(temp_test_dir):
    """
    Tests saving a configuration log in JSON format.
    """
    config_to_save = {'run_name': 'test_run_2', 'param2': 'value2'}
    output_path = temp_test_dir.join("config_log.json")

    utils.save_config_log(config_to_save, str(output_path), format='json')

    assert os.path.exists(output_path)

    # Verify content
    import json
    with open(output_path, 'r') as f:
        loaded_config = json.load(f)
    assert loaded_config == config_to_save

def test_save_config_log_invalid_format(temp_test_dir):
    """
    Tests that save_config_log raises ValueError for an unsupported format.
    """
    config_to_save = {'run_name': 'test_run_3'}
    output_path = temp_test_dir.join("config_log.txt")

    with pytest.raises(ValueError):
        utils.save_config_log(config_to_save, str(output_path), format='txt')

# --- Tests for check_cache ---

def test_check_cache_file_exists(temp_test_dir):
    """
    Tests check_cache returns True for a file that exists.
    """
    existing_file = temp_test_dir.join("cache_file.txt")
    existing_file.write("content")

    assert utils.check_cache(str(existing_file)) is True

def test_check_cache_file_does_not_exist(temp_test_dir):
    """
    Tests check_cache returns False for a file that does not exist.
    """
    non_existent_file = temp_test_dir.join("non_existent_cache_file.txt")

    assert utils.check_cache(str(non_existent_file)) is False
