"""Agent teleoperation for RoboCasa Human-50 (exp/robocasa_agent).

Re-collects the Human-50 demos with actions produced by an LLM-written scripted policy:
each Human-50 demo's scene (kitchen layout/style, fixtures, objects, initial robot/object
state, randomized cameras, generative textures) is restored exactly, and only the action
trajectory is new. See README.md in this folder.
"""
