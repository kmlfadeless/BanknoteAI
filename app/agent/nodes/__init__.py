"""The graph's nodes, grouped by what they are responsible for: plain functions that take the chat's state and return
what changes in it. A node that needs the services takes them as its first argument, `deps`; one that needs to know
whose run it is takes LangGraph's `runtime`. `build_graph` (app/agent/graph.py) wires them, routing.py connects them."""
