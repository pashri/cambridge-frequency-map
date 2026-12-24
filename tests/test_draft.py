"""Tests for changing a graph of streets."""
import networkx as nx
import numpy as np

from cfm.draft import Hub, draft_graph, merge_nodes


def test_merge_nodes_streets_end_exactly_at_their_nodes() -> None:
    """The ends of a moved line are its nodes to the last digit."""
    places = np.random.default_rng(seed=1).uniform(0, 1000, size=(40, 2))
    raw: nx.MultiGraph = nx.MultiGraph()
    for node, place in enumerate(places):
        raw.add_node(node, xy=place)
    for node in range(2, 40):
        raw.add_edge(node % 2, node, xy=places[[node % 2, node]])
    graph = draft_graph(raw=raw)

    merge_nodes(
        graph=graph,
        nodes=[0, 1],
        place=np.array([0.1, 0.7]),
        hub=Hub.JOIN,
        shortest=0,
    )

    assert graph.number_of_edges() == 38
    for start, end, data in graph.edges(data=True):
        assert np.array_equal(data['xy'][0], graph.nodes[start]['xy'])
        assert np.array_equal(data['xy'][-1], graph.nodes[end]['xy'])
