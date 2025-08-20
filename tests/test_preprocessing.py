import pytest
import pandas as pd
from src import preprocessing
import os

# --- Fixtures ---

@pytest.fixture(scope="module")
def sample_dataframe():
    """Provides a basic DataFrame for text cleaning tests."""
    data = {'raw_text': [
        "Here is a URL https://example.com and a <html>tag</html>.",
        "Text with â€œspecialâ€ quotes and markdown [link](http://test.com).",
        "<p>HTML</p> &amp; entities",
        "multiple   spaces and\nnewlines.",
        "all lowercase"
    ]}
    return pd.DataFrame(data)

@pytest.fixture(scope="module")
def sample_csv_path(tmpdir_factory):
    """Creates a sample CSV file for integration testing."""
    test_dir = tmpdir_factory.mktemp("test_preprocessing")
    csv_path = test_dir.join("sample_data.csv")

    # Recreate the sample data from the previous step in a temp directory
    # to make tests independent and self-contained.
    sample_data = """id,title,body,score,category
1,"First Post","This is the body of the first post. It contains a URL: https://example.com",10,A
2,"Second Post","Here is some text with <p>HTML tags</p> and &amp; entities.",5,B
3,"Third Post","A post with markdown [link](http://test.com) and some extra spaces.  ",20,A
4,"Fourth Post","this is lowercase text.",8,B
5,"Fifth Post","",15,C
6,"Sixth Post","This post has a title but the body is null.",,A
7,"Duplicate","This is a duplicate post body.",12,B
8,"Duplicate","This is a duplicate post body.",18,B
9,"Short","Short.",2,C
10,"Long Post","This is a very long post designed to be filtered out by length constraints if the configuration specifies it.",25,A
"""
    with open(csv_path, 'w', encoding='utf-8') as f:
        f.write(sample_data)

    return str(csv_path)


# --- Tests for _clean_text (Unit Tests) ---

def test_clean_text_url_removal():
    text = "Visit https://example.com or www.test.com"
    config = {'clean_apply_url_removal': True}
    cleaned = preprocessing._clean_text(text, config)
    assert "https://example.com" not in cleaned
    assert "www.test.com" not in cleaned

def test_clean_text_html_tag_removal():
    text = "<b>Bold</b> and <i>italic</i>"
    config = {'clean_apply_html_tag_removal': True}
    cleaned = preprocessing._clean_text(text, config)
    assert "<b>" not in cleaned
    assert "<i>" not in cleaned
    assert cleaned == "Bold and italic"

def test_clean_text_markdown_removal():
    text = "This is a [link text](http://example.com)"
    config = {'clean_apply_markdown_removal': True}
    cleaned = preprocessing._clean_text(text, config)
    assert cleaned == "This is a link text"

def test_clean_text_lowercase():
    text = "This Should Be Lowercase"
    config = {'clean_apply_lowercase': True}
    cleaned = preprocessing._clean_text(text, config)
    assert cleaned == "this should be lowercase"

def test_clean_text_all_steps():
    """Test a combination of cleaning steps."""
    text = '  Check out this [AMAZING link](http://test.com)! <p>It has EVERYTHING: https://everything.com</p>  '
    config = {
        'clean_apply_markdown_removal': True,
        'clean_apply_url_removal': True,
        'clean_apply_html_tag_removal': True,
        'clean_apply_lowercase': True
    }
    cleaned = preprocessing._clean_text(text, config)
    assert cleaned == "check out this amazing link! it has everything:"

# --- Tests for load_and_preprocess_data (Integration Test) ---

def test_load_and_preprocess_data_full_pipeline(sample_csv_path, tmpdir):
    """
    An integration test for the main preprocessing function.
    """
    # Define paths and configuration for this test run
    dropped_log_path = os.path.join(str(tmpdir), "dropped_rows.csv")

    config = {
        'file_path': sample_csv_path,
        'text_source_columns': ['title', 'body'],
        'unique_id_column': 'id',
        'required_columns_for_docs_creation': ['title', 'body'],
        'dropped_rows_output_path': dropped_log_path,

        # Cleaning params
        'clean_apply_url_removal': True,
        'clean_apply_html_tag_removal': True,
        'clean_apply_markdown_removal': True,
        'clean_apply_lowercase': True,

        # Filtering params
        'apply_length_filter': True,
        'min_doc_length': 3,
        'max_doc_length': 15,

        'apply_duplicate_removal': True,
        'column_for_duplicate_checking': 'docs',

        'apply_score_filter': True,
        'score_column_for_filtering': 'score',
        'min_score_for_filtering': 10,
    }

    # Run the function
    processed_df = preprocessing.load_and_preprocess_data(**config)

    # --- Assertions ---

    # 1. Check shape and columns
    assert processed_df is not None
    assert 'docs' in processed_df.columns
    assert 'doc_len' in processed_df.columns

    # 2. Check dropping of rows with missing values
    # Row 5 (empty body) and Row 6 (null body) should be dropped.
    assert 5 not in processed_df['id'].values
    assert 6 not in processed_df['id'].values
    assert os.path.exists(dropped_log_path) # Check that the log was created

    # 3. Check text cleaning
    # Example: Check row 1's 'docs' column
    # Original: "First Post This is the body of the first post. It contains a URL: https://example.com"
    # Expected: "first post this is the body of the first post. it contains a url:"
    doc_1_text = processed_df[processed_df['id'] == 1]['docs'].iloc[0]
    assert "https://" not in doc_1_text
    assert doc_1_text.islower()

    # 4. Check length filter
    # Row 9 ("short short.") has length 2, should be dropped.
    # Row 10 ("long post ...") has length > 15, should be dropped.
    assert 9 not in processed_df['id'].values
    assert 10 not in processed_df['id'].values

    # 5. Check duplicate filter
    # Row 8 is a duplicate of Row 7, should be dropped.
    assert 7 in processed_df['id'].values
    assert 8 not in processed_df['id'].values

    # 6. Check score filter
    # Row 2 (score 5) and Row 4 (score 8) should be dropped.
    assert 2 not in processed_df['id'].values
    assert 4 not in processed_df['id'].values

    # 7. Final check of remaining IDs
    # Should be left with IDs: 1 (score 10), 3 (score 20), 7 (score 12)
    expected_ids = {1, 3, 7}
    actual_ids = set(processed_df['id'].unique())
    assert actual_ids == expected_ids
