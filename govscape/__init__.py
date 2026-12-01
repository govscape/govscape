# Import from the submodules (e.g. govscape.config, govscape.server). The package
# itself imports nothing, so that a process which only needs a light part of it
# (e.g. a PDF extraction or OCR worker) doesn't load torch, the models and the
# indexes: each spawned worker would otherwise pay ~1 GB for them.
