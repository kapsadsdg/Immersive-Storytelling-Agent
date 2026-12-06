"""Optional media plugin (roadmap stage 7): storyboards, assets, media providers, Blender and FFmpeg plans.

Nothing in the text engine imports this package; the story engine, the web server and the CLI run without it.
It reads committed stories and writes only into its own media folder (STORY_MEDIA_DIR, one sub-folder per
branch). Real renders, real providers and uploads are off by default (see common.MediaSettings): without
them every step runs with local mock providers and the Blender and FFmpeg steps stop at a written plan.

Command line: python -m story_agent.multimedia --help
"""
