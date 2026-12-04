"""OCR implementations for text extraction from PDF pages.

Import each engine from its module: each pulls in its own heavy dependencies
(torch, transformers, easyocr), and an OCR worker should load only the one it
runs.
"""
