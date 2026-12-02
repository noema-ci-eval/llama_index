"""
Unit tests for Couchbase vector store internals using a mocked SDK.

These tests do not require a live Couchbase connection: the couchbase
Cluster/Bucket/Scope/Collection objects are mocked so that the constructor
checks, CRUD helpers, and query methods on CouchbaseVectorStoreBase,
CouchbaseSearchVectorStore, and CouchbaseQueryVectorStore can be exercised
in CI.
"""

from unittest.mock import MagicMock

import pytest
from couchbase.bucket import Bucket
from couchbase.cluster import Cluster
from couchbase.collection import Collection
from couchbase.scope import Scope

from llama_index.core.schema import TextNode
from llama_index.core.vector_stores.types import (
    FilterOperator,
    MetadataFilter,
    MetadataFilters,
    VectorStoreQuery,
)
from llama_index.vector_stores.couchbase.base import (
    CouchbaseQueryVectorStore,
    CouchbaseSearchVectorStore,
    QueryVectorSearchType,
    _convert_llamaindex_filters_to_sql,
)

BUCKET_NAME = "test_bucket"
SCOPE_NAME = "test_scope"
COLLECTION_NAME = "test_collection"
INDEX_NAME = "test_index"


def make_mock_cluster(
    bucket_exists: bool = True,
    scope_exists: bool = True,
    collection_exists: bool = True,
    index_exists: bool = True,
):
    """Build a mocked Couchbase cluster satisfying the constructor checks."""
    cluster = MagicMock(spec=Cluster)

    if bucket_exists:
        cluster.buckets.return_value.get_bucket.return_value = MagicMock()
    else:
        cluster.buckets.return_value.get_bucket.side_effect = Exception(
            "bucket not found"
        )

    mock_bucket = MagicMock(spec=Bucket)
    mock_scope = MagicMock(spec=Scope)
    mock_collection = MagicMock(spec=Collection)

    cluster.bucket.return_value = mock_bucket
    mock_bucket.scope.return_value = mock_scope
    mock_scope.collection.return_value = mock_collection

    collection_info = MagicMock()
    collection_info.name = COLLECTION_NAME if collection_exists else "other_collection"
    scope_info = MagicMock()
    scope_info.name = SCOPE_NAME if scope_exists else "other_scope"
    scope_info.collections = [collection_info]

    mock_bucket.collections.return_value.get_all_scopes.return_value = [scope_info]

    index_info = MagicMock()
    index_info.name = INDEX_NAME if index_exists else "other_index"
    mock_scope.search_indexes.return_value.get_all_indexes.return_value = [index_info]
    cluster.search_indexes.return_value.get_all_indexes.return_value = [index_info]

    return cluster, mock_bucket, mock_scope, mock_collection


def make_search_store(**overrides) -> CouchbaseSearchVectorStore:
    cluster, _, _, _ = make_mock_cluster(**overrides)
    return CouchbaseSearchVectorStore(
        cluster=cluster,
        bucket_name=BUCKET_NAME,
        scope_name=SCOPE_NAME,
        collection_name=COLLECTION_NAME,
        index_name=INDEX_NAME,
    )


def make_query_store(**kwargs) -> CouchbaseQueryVectorStore:
    overrides = {
        k: kwargs.pop(k)
        for k in ("bucket_exists", "scope_exists", "collection_exists", "index_exists")
        if k in kwargs
    }
    cluster, _, _, _ = make_mock_cluster(**overrides)
    kwargs.setdefault("search_type", "ANN")
    kwargs.setdefault("similarity", "COSINE")
    return CouchbaseQueryVectorStore(
        cluster=cluster,
        bucket_name=BUCKET_NAME,
        scope_name=SCOPE_NAME,
        collection_name=COLLECTION_NAME,
        **kwargs,
    )


# ---------------------------------------------------------------------------
# CouchbaseVectorStoreBase: construction and validation
# ---------------------------------------------------------------------------


def test_init_success_search_store():
    store = make_search_store()
    assert store.client is not None
    assert store.bucket is not None
    assert store.scope is not None
    assert store.collection is not None


def test_init_missing_bucket_raises():
    with pytest.raises(ValueError, match="does not exist"):
        make_search_store(bucket_exists=False)


def test_init_missing_scope_raises():
    with pytest.raises(ValueError, match="Scope .* not found"):
        make_search_store(scope_exists=False)


def test_init_missing_collection_raises():
    with pytest.raises(ValueError, match="Collection .* not found"):
        make_search_store(collection_exists=False)


def test_init_missing_index_raises():
    with pytest.raises(ValueError, match="Index .* does not exist"):
        make_search_store(index_exists=False)


def test_init_requires_bucket_name():
    cluster, _, _, _ = make_mock_cluster()
    with pytest.raises(ValueError, match="bucket_name"):
        CouchbaseSearchVectorStore(
            cluster=cluster,
            bucket_name="",
            scope_name=SCOPE_NAME,
            collection_name=COLLECTION_NAME,
            index_name=INDEX_NAME,
        )


def test_init_requires_valid_cluster_type():
    with pytest.raises(ValueError, match="should be an instance"):
        CouchbaseSearchVectorStore(
            cluster=object(),
            bucket_name=BUCKET_NAME,
            scope_name=SCOPE_NAME,
            collection_name=COLLECTION_NAME,
            index_name=INDEX_NAME,
        )


def test_init_requires_index_name():
    cluster, _, _, _ = make_mock_cluster()
    with pytest.raises(ValueError, match="index_name"):
        CouchbaseSearchVectorStore(
            cluster=cluster,
            bucket_name=BUCKET_NAME,
            scope_name=SCOPE_NAME,
            collection_name=COLLECTION_NAME,
            index_name="",
        )


# ---------------------------------------------------------------------------
# add / delete
# ---------------------------------------------------------------------------


def test_delete_executes_query_with_named_parameters():
    store = make_search_store()
    mock_execute = MagicMock()
    store.scope.query.return_value.execute = mock_execute

    store.delete("doc-123")

    args, _ = store.scope.query.call_args
    query_options = args[1]
    assert query_options["named_parameters"] == {"ref_doc_id": "doc-123"}
    mock_execute.assert_called_once()


def test_delete_reraises_on_error():
    store = make_search_store()
    store.scope.query.side_effect = Exception("boom")

    with pytest.raises(Exception, match="boom"):
        store.delete("doc-123")


def test_add_upserts_nodes_in_batch():
    store = make_search_store()
    result = MagicMock()
    result.all_ok = True
    store.collection.upsert_multi.return_value = result

    node = TextNode(text="hello world", id_="node-1", metadata={"genre": "comedy"})
    doc_ids = store.add([node])

    assert doc_ids == ["node-1"]
    store.collection.upsert_multi.assert_called_once()


# ---------------------------------------------------------------------------
# _format_metadata
# ---------------------------------------------------------------------------


def test_format_metadata_strips_prefix():
    store = make_search_store()
    row_fields = {"metadata.genre": "comedy", "other_field": "value"}
    formatted = store._format_metadata(row_fields)
    assert formatted == {"genre": "comedy", "other_field": "value"}


# ---------------------------------------------------------------------------
# _convert_llamaindex_filters_to_sql
# ---------------------------------------------------------------------------


def test_convert_filters_to_sql_empty():
    assert _convert_llamaindex_filters_to_sql(None, "metadata") == ""
    assert (
        _convert_llamaindex_filters_to_sql(MetadataFilters(filters=[]), "metadata")
        == ""
    )


def test_convert_filters_to_sql_eq_and_ne():
    filters = MetadataFilters(
        filters=[
            MetadataFilter(key="genre", value="comedy", operator=FilterOperator.EQ),
            MetadataFilter(key="pages", value=10, operator=FilterOperator.EQ),
            MetadataFilter(key="genre", value="comedy", operator=FilterOperator.NE),
            MetadataFilter(key="pages", value=10, operator=FilterOperator.NE),
        ],
        condition="or",
    )
    sql = _convert_llamaindex_filters_to_sql(filters, "metadata")
    assert "d.metadata.genre = 'comedy'" in sql
    assert "d.metadata.pages = 10" in sql
    assert "d.metadata.genre != 'comedy'" in sql
    assert "d.metadata.pages != 10" in sql
    assert " OR " in sql


def test_convert_filters_to_sql_comparisons():
    filters = MetadataFilters(
        filters=[
            MetadataFilter(key="pages", value=5, operator=FilterOperator.GT),
            MetadataFilter(key="pages", value=5, operator=FilterOperator.GTE),
            MetadataFilter(key="pages", value=5, operator=FilterOperator.LT),
            MetadataFilter(key="pages", value=5, operator=FilterOperator.LTE),
        ],
        condition="and",
    )
    sql = _convert_llamaindex_filters_to_sql(filters, "metadata")
    assert "d.metadata.pages > 5" in sql
    assert "d.metadata.pages >= 5" in sql
    assert "d.metadata.pages < 5" in sql
    assert "d.metadata.pages <= 5" in sql
    assert " AND " in sql


def test_convert_filters_to_sql_in_operator():
    filters = MetadataFilters(
        filters=[
            MetadataFilter(
                key="genre", value=["comedy", "drama"], operator=FilterOperator.IN
            ),
        ],
    )
    sql = _convert_llamaindex_filters_to_sql(filters, "metadata")
    assert "d.metadata.genre IN ['comedy', 'drama']" in sql


def test_convert_filters_to_sql_in_operator_requires_list():
    filters = MetadataFilters(
        filters=[
            MetadataFilter(key="genre", value="comedy", operator=FilterOperator.IN),
        ],
    )
    with pytest.raises(ValueError, match="expects a list value"):
        _convert_llamaindex_filters_to_sql(filters, "metadata")


def test_convert_filters_to_sql_unsupported_operator():
    filters = MetadataFilters(
        filters=[
            MetadataFilter(
                key="genre", value="comedy", operator=FilterOperator.CONTAINS
            ),
        ],
    )
    with pytest.raises(ValueError, match="Unsupported filter operator"):
        _convert_llamaindex_filters_to_sql(filters, "metadata")


def test_convert_filters_to_sql_nested_filters():
    inner = MetadataFilters(
        filters=[
            MetadataFilter(key="pages", value=5, operator=FilterOperator.GT),
        ],
    )
    outer = MetadataFilters(filters=[inner], condition="and")
    sql = _convert_llamaindex_filters_to_sql(outer, "metadata")
    assert sql == "(d.metadata.pages > 5)"


def test_convert_filters_to_sql_skips_unsupported_filter_type():
    filters = MetadataFilters(filters=[])
    filters.filters.append("not-a-filter")

    sql = _convert_llamaindex_filters_to_sql(filters, "metadata")
    assert sql == ""


# ---------------------------------------------------------------------------
# CouchbaseQueryVectorStore
# ---------------------------------------------------------------------------


def test_query_store_init_converts_string_search_type():
    store = make_query_store(search_type="KNN")
    assert store._search_type == QueryVectorSearchType.KNN
    assert store._similarity == "COSINE"


def test_query_store_requires_query_embedding():
    store = make_query_store()
    with pytest.raises(ValueError, match="must not be empty"):
        store.query(VectorStoreQuery(query_embedding=None))


def _mock_query_rows(rows):
    result = MagicMock()
    result.rows.return_value = iter(rows)
    return result


def test_query_store_ann_search_returns_nodes():
    store = make_query_store(search_type="ANN")
    row = {
        "id": "node-1",
        "text": "hello",
        "score": 0.5,
        "metadata": {"genre": "comedy"},
    }
    store.client.query.return_value = _mock_query_rows([row])

    result = store.query(
        VectorStoreQuery(query_embedding=[0.1, 0.2], similarity_top_k=3)
    )

    assert result.ids == ["node-1"]
    assert result.similarities == [0.5]
    assert result.nodes[0].node_id == "node-1"

    query_str = store.client.query.call_args[0][0]
    assert "APPROX_VECTOR_DISTANCE" in query_str


def test_query_store_knn_search_uses_vector_distance():
    store = make_query_store(search_type="KNN")
    store.client.query.return_value = _mock_query_rows([])

    store.query(VectorStoreQuery(query_embedding=[0.1, 0.2], similarity_top_k=3))

    query_str = store.client.query.call_args[0][0]
    assert "VECTOR_DISTANCE" in query_str
    assert "APPROX_VECTOR_DISTANCE" not in query_str


def test_query_store_applies_filters_and_nprobes():
    store = make_query_store(search_type="ANN", nprobes=8)
    store.client.query.return_value = _mock_query_rows([])

    filters = MetadataFilters(
        filters=[
            MetadataFilter(key="genre", value="comedy", operator=FilterOperator.EQ)
        ]
    )
    store.query(
        VectorStoreQuery(
            query_embedding=[0.1, 0.2],
            similarity_top_k=3,
            filters=filters,
        )
    )

    query_str = store.client.query.call_args[0][0]
    assert "WHERE d.metadata.genre = 'comedy'" in query_str
    assert ", 8)" in query_str


def test_query_store_output_fields():
    store = make_query_store()
    store.client.query.return_value = _mock_query_rows([])

    store.query(
        VectorStoreQuery(
            query_embedding=[0.1, 0.2], similarity_top_k=3, output_fields=["a", "b"]
        )
    )

    query_str = store.client.query.call_args[0][0]
    assert "SELECT a,b," in query_str


def test_query_store_falls_back_to_text_node_on_metadata_error():
    store = make_query_store()
    row = {
        "id": "node-1",
        "text": "hello",
        "score": 0.5,
        # a plain metadata dict lacks the "_node_content" key that
        # metadata_dict_to_node needs, so it should fall back to TextNode
        "metadata": {"genre": "comedy"},
    }
    store.client.query.return_value = _mock_query_rows([row])

    result = store.query(VectorStoreQuery(query_embedding=[0.1], similarity_top_k=1))

    assert isinstance(result.nodes[0], TextNode)
    assert result.nodes[0].node_id == "node-1"


def test_query_store_wraps_execution_errors():
    store = make_query_store()
    store.client.query.side_effect = Exception("connection lost")

    with pytest.raises(ValueError, match="Vector search failed"):
        store.query(VectorStoreQuery(query_embedding=[0.1], similarity_top_k=1))
