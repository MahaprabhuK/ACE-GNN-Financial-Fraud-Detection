import streamlit as st


# ============================================================
# SHARED DASHBOARD BACKEND
#
# Loads the heavy objects exactly once per Streamlit session
# server and shares them across all dashboard pages.
# ============================================================


@st.cache_resource
def get_predictor():

    from src.app.predictor import load_system

    graph, model = load_system()

    return graph, model


@st.cache_resource
def get_prediction_service():

    from src.app.predictor import predict

    graph, model = get_predictor()

    memo_cache = {}

    def predict_fn(tx_id):

        if tx_id not in memo_cache:

            memo_cache[tx_id] = predict(
                graph,
                model,
                tx_id,
            )

        return memo_cache[tx_id]

    return graph, model, predict_fn


@st.cache_resource
def get_branches():

    from src.stream.bank_mapping import load_branches

    return load_branches()


@st.cache_data
def get_illicit_sample(_graph, size=25):

    import random

    rng = random.Random(7)

    illicit = [
        node
        for node in _graph.nodes()
        if _graph.nodes[node].get("label") == 1
        and _graph.out_degree(node) >= 1
    ]

    rng.shuffle(illicit)

    return illicit[:size]
