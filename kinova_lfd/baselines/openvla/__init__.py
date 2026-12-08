"""OpenVLA baseline: persistent model server + teleop handoff.

- ``open_vla``: model wrapper, FastAPI server (``openvla_server``), and ``OpenVlaClient``.
- ``adapter``: action -> TCP twist conversion, async inference worker, and ``VlaTeleopAdapter``.

Nothing is imported here so that ``python -m kinova_lfd.baselines.openvla.open_vla`` runs cleanly
and the server does not pull in the robot stack.
"""
