"""
This file is part of CI-impacts-information-retrieval.

CI-impacts-information-retrieval: program to extract information about damage to critical
infrastructure and its cascading effects on other infrastructure, society, economy and environment.
Copyright (C) 2026  Digital Water Systems, TU Berlin, contact: Anna Buch <anna.buch@tu-berlin.de>

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU Affero General Public License as
published by the Free Software Foundation, either version 3 of the
License, or (at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU Affero General Public License for more details.

You should have received a copy of the GNU Affero General Public License
along with this program.  If not, see <https://www.gnu.org/licenses/>.
License of this project: <https://github.com/SWN-group-at-TU-Berlin/CI-impacts-information-retrieval/blob/main/LICENSE.md>

---

Multilingual Translator from any EU-language -> english
"""

import gc
import re

import langdetect
import nltk
import torch
import transformers
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)

from src.settings import init_logger, settings

logger = init_logger(__name__)

nltk.download("punkt_tab")


# Multilingual Translator


# should be enough for sentence wise translation of each chunk (limiation: no context-related translation based on previous text)
# taken from: https://thepythoncode.com/article/machine-translation-using-huggingface-transformers-in-python
def init_helsinki_nlp(src_language: str, dst_language: str) -> tuple[transformers.PreTrainedModel, transformers.PreTrainedTokenizerBase]:
    """
    Given the source and destination languages, returns the appropriate model and tokenizer
    See the language codes here: https://developers.google.com/admin-sdk/directory/v1/languages
    For the 3-character language codes, you can google for the code!
    """

    gc.collect()
    torch.cuda.empty_cache()
    torch.no_grad()

    # construct our model name
    model_name = f"Helsinki-NLP/opus-mt-{src_language}-{dst_language}"

    model_dir = settings.HF_CACHE_DIR  # None: default cache of Hugging Face
    logger.info(f"Loading {model_name} (cache: {model_dir or 'Hugging Face default'})")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )

    device = transformers.infer_device()
    if device != "cuda":
        logger.info(f"Using device: {device}")

    # Model and Tokenizer initialization, downloaded into the cache on first use
    model = AutoModelForSeq2SeqLM.from_pretrained(
        model_name,
        cache_dir=model_dir,
        dtype="auto",
        quantization_config=bnb_config,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True, cache_dir=model_dir, backend="sentencepiece")

    ## reduce further memory usage
    model = model.to(device)
    model.use_checkpointing = True
    torch.cuda.empty_cache()

    return model, tokenizer


def translate_2_english(src_language_doc: str, doc: list | str) -> list | str:
    """Translate a text or a list of document chunks (.page_content or .text) to English using Helsinki NLP models"""

    dst_language = "en"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # load appropriate Helsinki model and tokenizer
    model, tokenizer = init_helsinki_nlp(src_language_doc, dst_language)

    # TODO condense try except blocks when handling string input
    # ISSUE: when doc is list[doc] then translation per chunk is needed, but when doc is single string then direct translation

    if isinstance(doc, list):  # doc == Docling object or ConversionResult
        for j, chunk in enumerate(doc):
            try:
                src_text = chunk.page_content
            except AttributeError:
                src_text = chunk.text

            if src_text.strip() == "":
                continue

            # detect language type for each chunk if text is not empty or too short
            try:
                src_language = langdetect.detect(src_text)
            except langdetect.lang_detect_exception.LangDetectException:
                logger.warning(f"Language detection failed for chunk {j} with text: {src_text[:30]}... Skipping translation for this chunk.")
                continue

            supported_languages = [
                "fr",
                "de",
                "es",
                "it",
                "nl",
            ]  # TODO make as global var in config file

            if (src_language == dst_language) or (src_language not in supported_languages):
                # write back to document  # TODO condense try except blocks when handling string input
                try:
                    doc[j].page_content = src_text
                except ValueError:
                    doc[j].text = src_text

            # tokenize the input text and move to the appropriate device
            inputs = tokenizer.encode(src_text, return_tensors="pt", max_length=2048, truncation=True)
            inputs = inputs.to(device)

            # generate the translation output using greedy search,
            # TODO recheck difference to greedy search
            beam_outputs = model.generate(inputs, num_beams=3)

            # decode the output and ignore special tokens
            dst_text = tokenizer.decode(beam_outputs[0], skip_special_tokens=True)

            # write back to document
            try:
                doc[j].page_content = dst_text
            except ValueError:
                doc[j].text = dst_text

    if isinstance(doc, str):
        src_text = doc

        # detect language type for each chunk if text is not empty or too short
        src_language = langdetect.detect(src_text)

        supported_languages = [
            "fr",
            "de",
            "es",
            "it",
            "nl",
        ]  # TODO make as global var in config file
        if (src_language == dst_language) or (src_language not in supported_languages):
            logger.info("Source and destination language for text are identical or unsupported. Skipping translation.")

        ## NOTE workaround
        # keeps sentences which would be missed by Helsinki models in longer paragraphs
        # probably due to max_token_limit for Helsinki_models
        if len(nltk.word_tokenize(src_text)) > 150:
            dst_text: str = ""
            src_halfs = split_long_paragraph(src_text)

            for half in src_halfs:
                half = "".join(half)  # [str] -> str
                # tokenize the input text and move to the appropriate device
                inputs = tokenizer.encode(half, return_tensors="pt", max_length=512, truncation=True)
                inputs = inputs.to(device)
                # generate the translation output using beam search
                beam_outputs = model.generate(inputs, num_beams=3)
                # decode the output and ignore special tokens
                dst_half = tokenizer.decode(beam_outputs[0], skip_special_tokens=True)
                dst_text += dst_half

        # shorter paragraphs
        else:
            # tokenize the input text and move to the appropriate device
            inputs = tokenizer.encode(src_text, return_tensors="pt", max_length=512, truncation=True)
            inputs = inputs.to(device)

            # generate the translation output using beam search
            beam_outputs = model.generate(inputs, num_beams=3)

            # decode the output and ignore special tokens
            dst_text = tokenizer.decode(beam_outputs[0], skip_special_tokens=True)

        # write back to document
        doc = dst_text.replace("\n", " ")

    # cleaning up memory after translation
    gc.collect()
    torch.no_grad()

    return doc


def split_sentences_keep_sep(text: str) -> list[str]:
    """Split text into sentences at "." followed by an uppercase letter, the "." is kept"""
    # #Abbreviations of names ad
    re.compile(
        r"(?:e\.g|i\.e)\.$",
        flags=re.IGNORECASE,
    )
    # pattern: ignore digits and when "." is followed by lowercase latter (3.000, 3. hans), keep separator "."
    sep_re = re.compile(r".+?(?:(?<!\d)\.(?!\d)(?=\s+[A-Z])|$)", re.DOTALL)

    # protect abbreviations so they do not get split
    protected = " ".join([w.replace(".", "§") if w in ["e.g.", "i.e."] else w for w in text.split()])
    # split at "." when it is not decimal number and after followed by uppercase letter
    parts = [m.group(0) for m in sep_re.finditer(protected)]

    # drop empty strings and restore abbreviations
    parts = [p.replace("§", ".") for p in parts if p]

    return parts


def split_long_paragraph(text: str) -> tuple[list[str], list[str]]:
    """Split the sentences of a paragraph into two halves"""
    # issue: Helsinki models drop last sentences in long paragraphs, probably due to fix max_token_limit=512 in Helsinki_models
    # solved: half paragraph and translate each half separate
    text_list = split_sentences_keep_sep(text)
    half = len(text_list) // 2
    return text_list[:half], text_list[half:]
