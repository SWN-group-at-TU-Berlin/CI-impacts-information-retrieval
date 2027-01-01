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

Parse and clean text sources
"""

import gc
import re
import warnings
from collections.abc import Callable, Iterable
from contextlib import suppress
from pathlib import Path

import nltk
import pandas as pd
import torch
import urllib3
from docling.datamodel.pipeline_options import EasyOcrOptions, PdfPipelineOptions
from docling.document_converter import ConversionResult, DocumentConverter, InputFormat, PdfFormatOption
from docling_core.types import DoclingDocument
from docling_core.types.doc import CoordOrigin, DocItemLabel
from docling_core.types.doc.document import DocItem, ListItem, SectionHeaderItem, TextItem
from lingua import Language, LanguageDetectorBuilder
from lxml import html
from lxml.html import HtmlElement
from nltk.stem import PorterStemmer, WordNetLemmatizer

import src.models.llm_translate as lm
from src.settings import init_logger, settings

logger = init_logger(__name__)


class DocumentParser:
    """Class for parsing and cleaning documents."""

    def __init__(self) -> None:
        # OCR pipeline configs
        self.artifacts_path = settings.DOCLING_ARTIFACTS
        self.artifacts_path.mkdir(parents=True, exist_ok=True)

        # EASY-OCR and pipeline options
        ocr_options = EasyOcrOptions(
            lang=["fr", "de", "es", "it", "nl"],
            download_enabled=True,
        )
        pipeline_opts = PdfPipelineOptions(
            artifacts_path=self.artifacts_path,
            do_ocr=True,  # Required for text extraction
            do_table_structure=False,  # Disable table analysis as not needed, and not well working for EasyOCR
            generate_picture_images=False,
            ocr_options=ocr_options,
        )

        # PDF format options
        pdf_format_option = PdfFormatOption(
            pipeline_options=pipeline_opts,
        )
        # init pdf converter
        self.ocr_converter = DocumentConverter(format_options={InputFormat.PDF: pdf_format_option})


def extract_citation_info(citation_text: str) -> tuple[str, str, str]:
    """Extract citation information from the document title (i.e. citation id)."""

    citation_pattern = r"(.*?)(\d{4})(.*)"  # split at first occurrence of year
    authors, year, title = re.findall(citation_pattern, citation_text)[0]  # [:2]
    authors = authors.replace("et al ", "")

    return authors, year, title


def remove_urls(document_text: str) -> str:
    """Remove URLs from the document text."""
    url_pattern = r"http\S+|www\S+|https\S+"
    document_text_no_urls = re.sub(url_pattern, "", document_text, flags=re.MULTILINE)  # find urls everywhere in text
    return document_text_no_urls


def remove_references(document_text: str) -> str:
    """Cut the text after the last References/Bibliography heading, the heading itself is kept"""
    # search for reference section
    pattern = re.compile(r"^(References|REFERENCES|Bibliography|BIBLIOGRAPHY)$", flags=re.MULTILINE)
    # re.MULTILINE in combination with "^" and case sensitive : find search words only when they are at beginning of a new line
    matches = list(pattern.finditer(document_text))
    matches_list = [i.group() for i in matches]

    if len(matches_list) != 1:
        warnings.warn(
            f"""Expected one match, but found {len(matches_list)} matches,
                taking the last occurred match for determining the start of the reference section."""
        )
    if matches:
        last_match = matches[-1]
        start_index = last_match.end()
        document_text_no_references = document_text[:start_index].strip()
        return document_text_no_references
    else:
        logger.warning("No References section found!")
        return document_text


def remove_headers_footers(conv_file: ConversionResult) -> tuple[ConversionResult, list[list]]:
    """Delete body texts shorter than 50 characters (except section headers), returns the document and the dropped items"""
    ## remove headers and footers from the document
    total_texts = len(conv_file.document.texts)
    logger.info(f"Total texts in document: {total_texts}")

    text_items = [x for x in conv_file.document.texts if isinstance(x, TextItem)]

    text_items_to_drop = []
    text_items_to_drop_visualization = []

    ## select text items to drop based on their number of chars, e.g. headers/footers, text in figures
    for i in text_items:
        # FIXME still removes some subsection headers due that they arent tagged as SECTION_HEADER
        # each of the conditions has a drawback
        #   char threshold removes some subsection tiles thus apply it not for text_items marked as SECTION_HEADER,
        #   "BODY" includes also words in images,
        # IDEA check intermediate markdown (Korzilius, Mohr) if subsection headers are rendered by \n\n <subsection header> \n or similarly
        if i.content_layer.name == "BODY" and len(i.text) < 50 and i.label.name != "SECTION_HEADER":
            text_items_to_drop.append(i)
            text_items_to_drop_visualization.append([len(i.text), i.text, i])

    ## drop selected text items
    conv_file.document.delete_items(node_items=text_items_to_drop)

    logger.info(f"Total texts after deletion: {len(conv_file.document.texts)}")

    return conv_file, text_items_to_drop_visualization


### taken and adapted from https://github.com/brucenielson/BookSearchArchive/blob/e2d6c4145d7931648d5854ba29186cbec8150e87/docling_parser.py
### and related blog post: https://www.mindfiretechnology.com/blog/archive/finding-paragraphs-in-pdfs-using-ibm-s-docling/
def clean_text(p_str: str) -> str:
    """Normalize whitespace and punctuation spacing, drop footnote numbers at the end of the text"""
    p_str = str(p_str).strip()  # Convert text to a string and remove leading/trailing whitespace
    p_str = p_str.encode("utf-8").decode("utf-8")
    p_str = re.sub(r"\s+", " ", p_str).strip()  # Replace multiple whitespace with single space
    p_str = re.sub(r"([.!?]) '", r"\1'", p_str)  # Remove the space between punctuation (.!?) and '
    p_str = re.sub(r'([.!?]) "', r'\1"', p_str)  # Remove the space between punctuation (.!?) and "
    p_str = re.sub(r"\s+\)", ")", p_str)  # Remove whitespace before a closing parenthesis
    p_str = re.sub(r"\s+]", "]", p_str)  # Remove whitespace before a closing square bracket
    p_str = re.sub(r"\s+}", "}", p_str)  # Remove whitespace before a closing curly brace
    p_str = re.sub(r"\s+,", ",", p_str)  # Remove whitespace before a comma
    p_str = re.sub(r"\(\s+", "(", p_str)  # Remove whitespace after an opening parenthesis
    p_str = re.sub(r"\[\s+", "[", p_str)  # Remove whitespace after an opening square bracket
    p_str = re.sub(r"\{\s+", "{", p_str)  # Remove whitespace after an opening curly brace
    p_str = re.sub(r"(?<=\s)\.([a-zA-Z])", r"\1", p_str)  # Remove a period that follows a whitespace and comes before a letter
    p_str = re.sub(r"\s+\.", ".", p_str)  # Remove any whitespace before a period

    # Remove footnote numbers at end of a sentence. Check for a digit at the end and drop it
    # until there are no more digits or the sentence is now a valid end of a sentence.
    while p_str and p_str[-1].isdigit() and not is_sentence_end(p_str):
        p_str = p_str[:-1].strip()

    return p_str


##########################  MY FUNCS
def remove_figure_references(p_str: str) -> str:
    """Remove figure references in brackets, e.g. (A1) or (B20)"""
    # remove potential figure reference when they are colsed by bracketss, e.g. (A1), (B20)
    # this is done to avoid mismatches with road names
    p_str = re.sub(r"\s+\([A-Z][0-9]{1,}\)", "", p_str)
    return p_str


def is_reference_section(document_text: str) -> bool | None:
    """True if the text has a References/Bibliography heading line, else None"""
    # search for reference section
    pattern = re.compile(r"^(References|REFERENCES|Bibliography|BIBLIOGRAPHY)$", flags=re.MULTILINE)
    # re.MULTILINE in combination with "^" and case sensitive : find search words only when they are at beginning of a new line
    matches = re.findall(pattern, document_text)
    if matches:
        logger.info("Reference section found!")
        return True


def is_conclusions_section(document_text: str) -> bool | None:
    """True if the text mentions "discussion" or "conclusions", else None"""
    # search for disucssion/conclusion section
    pattern = re.compile(r"Discussion|discussion|Conclusions|conclusions", flags=re.MULTILINE)
    # re.MULTILINE in combination with "^" and case sensitive : find search words only when they are at beginning of a new line
    matches = re.findall(pattern, document_text)
    if matches:
        return True


def is_abstract(document_text: str) -> bool | None:
    """True for an abstract/summary/foreword heading or a text containing "Abstract", else None"""
    # search for abstract section or "Abstract." mentioning in text-body-size (e.g .Koks2022, kettle2020)
    pattern = re.compile(r"^(ABSTRACT|Abstract|SUMMARY|FOREWORD|Summary|Zusammenfassung)$|Abstract.", flags=re.MULTILINE)
    # re.MULTILINE in combination with "^" and case sensitive : find search words only when they are at beginning of a new line
    matches = re.findall(pattern, document_text)
    if matches:
        return True


def is_not_running_text(text: SectionHeaderItem | ListItem | TextItem) -> bool | None:
    """True if the item belongs to a picture, table or group, else None"""
    # find figure or table text or figure/table text marked as group, e.g. axis-labels, table text, figure annotations etc.  (<= 3 words, parent=picture).
    pattern = re.compile(r"(#/pictures/*|#/tables/*|#/groups/*)", flags=re.MULTILINE)
    matches = re.findall(pattern, text.parent.cref)  # and (len(text.text.split()) <= 3)
    if matches:
        return True


def is_caption(text: SectionHeaderItem | ListItem | TextItem) -> bool:
    """True if the item is labelled as caption"""
    return text.label._value_ == "caption"


###################


def is_sentence_end(text: str) -> bool:
    """True if the text ends with . ? or !, also when followed by a closing bracket or quote"""
    has_end_punctuation: bool = is_ends_with_punctuation(text)
    # Does it end with a closing bracket, quote, etc.?
    ends_with_bracket: bool = text.endswith(")") or text.endswith("]") or text.endswith("}") or text.endswith('"') or text.endswith("'")
    return has_end_punctuation or (ends_with_bracket and is_ends_with_punctuation(text[0:-1]))


def combine_paragraphs(p1_str: str, p2_str: str) -> str:
    """Join two paragraphs, with a newline if the first ends a sentence, else with a space"""
    # If the paragraph ends without final punctuation, combine it with the next paragraph
    if is_sentence_end(p1_str):
        return p1_str + "\n" + p2_str
    else:
        return p1_str + " " + p2_str


def is_section_header(text: SectionHeaderItem | ListItem | TextItem | None) -> bool:
    """True if the item is labelled as section header, False for None"""
    if text is None:
        return False
    return text.label._value_ == "section_header"


def is_page_footer(text: SectionHeaderItem | ListItem | TextItem) -> bool:
    """True if the item is labelled as page footer"""
    return text.label._value_ == "page_footer"


def is_page_header(text: SectionHeaderItem | ListItem | TextItem) -> bool:
    """True if the item is labelled as page header"""
    return text.label._value_ == "page_header"


def is_footnote(text: SectionHeaderItem | ListItem | TextItem) -> bool:
    """True if the item is labelled as footnote"""
    return text.label._value_ == "footnote"


def is_list_item(text: SectionHeaderItem | ListItem | TextItem) -> bool:
    """True if the item is labelled as list item"""
    return text.label._value_ == "list_item"


def is_text_break(text: SectionHeaderItem | ListItem | TextItem) -> bool:
    """True for page headers, section headers and footnotes"""
    return is_page_header(text) or is_section_header(text) or is_footnote(text)


def is_page_not_text(text: SectionHeaderItem | ListItem | TextItem) -> bool:
    """True if the item is not labelled as text, list item or formula"""
    return text.label._value_ not in ["text", "list_item", "formula"]


def is_page_text(text: SectionHeaderItem | ListItem | TextItem) -> bool:
    """True if the item is labelled as text, list item or formula"""
    return not is_page_not_text(text)


def is_ends_with_punctuation(text: str) -> bool:
    """True if the text ends with . ? or !"""
    return text.endswith(".") or text.endswith("?") or text.endswith("!")


def is_too_short(doc_item: DocItem, threshold: int = 2) -> bool:
    """True for a text item with at most threshold characters"""
    return doc_item.label._value_ == "text" and len(doc_item.text) <= threshold


def is_bottom_note(text: DocItem, near_bottom: bool = False) -> bool | re.Match[str]:
    """Truthy if the text starts like a footnote: a number directly followed by a letter, a "·",
    or (only near the bottom of the page) another number
    """
    # If it is specifically digits followed by a period, followed by a space, and it is
    # a section header or a list item, then it is NOT a bottom note
    if bool(re.match(r"^\d+\.\s", text.text)) and (is_section_header(text) or is_list_item(text)):
        return False
    # If it's digits followed by a letter without a space then it's a bottom note
    if bool(re.match(r"^\d+[A-Za-z]", text.text)):
        return True

    if text is None or not is_page_text(text):
        return False
    # Check for · at the beginning of the line. This is often how OCR represents footnote number.
    if text.text.startswith("·") and not text.text.startswith("· "):
        return True

    if re.match(r"^\d", text.text):
        # If the first digit is zero, it can't be a footnote because that should never happen.
        if text.text.startswith("0"):
            return False
        if near_bottom:
            # Check if this is three digits with the third digit being a 1 followed by a space
            # This is usually where the last 1 was supposed to be an 'I'.
            return re.match(r"^\d{1,2}1 ", text.text) or not is_list_item(text)

    return False


def is_near_bottom(doc_item: DocItem, same_page_items: list[DocItem], threshold: float = 0.5) -> bool:
    """True if the item lies in the bottom part of its page, False if it has no bounding box.
    threshold is a fraction of the page height, which is estimated from the bounding boxes of same_page_items.
    """
    # Check if the DocItem has provenance data with a bounding box
    if hasattr(doc_item.prov[0], "bbox"):
        bbox = doc_item.prov[0].bbox
    else:
        return False  # No bounding box available

    # Extract the coordinate origin and bounding box coordinates
    coord_origin = bbox.coord_origin
    _x0, _y0, _x1, y1 = bbox.l, bbox.b, bbox.r, bbox.t

    # Find the maximum y1 value on the page
    page_top: float = max(item.prov[0].bbox.t for item in same_page_items if hasattr(item.prov[0], "bbox"))
    # Find the min y1 value on the page
    page_bottom: float = min(item.prov[0].bbox.b for item in same_page_items if hasattr(item.prov[0], "bbox"))
    page_size: float = page_top - page_bottom
    # Threshold is page_bottom + (size of page * threshold amount) (i.e. % of page to be considered the 'bottom')
    bottom_threshold: float = page_bottom + (page_size * threshold)

    if coord_origin == CoordOrigin.BOTTOMLEFT:
        # In this system, y1 is the distance from the top of the paragraph to the bottom of the page
        return y1 <= bottom_threshold
    elif coord_origin == CoordOrigin.TOPLEFT:
        # In this system, y1 is the distance from the top of the paragraph to the top of the page
        return y1 >= bottom_threshold
    else:
        raise ValueError("Unknown coordinate origin.")


def is_text_item(item: SectionHeaderItem | ListItem | TextItem) -> bool:
    """False for section headers, page headers and page footers"""
    return not (
        is_section_header(item) or is_page_footer(item) or is_page_header(item)
        # or is_reference_section(item)
    )


def get_next_text(texts: list[SectionHeaderItem | ListItem | TextItem], i: int) -> ListItem | TextItem | None:
    """Next text item after index i which is no page header/footer or section header, None if there is none"""
    # Seek through the list of texts to find the next text item using is_text_item
    # Should return None if no more text items are found
    for j in range(i + 1, len(texts)):
        if j < len(texts) and is_text_item(texts[j]):  # skips page headers/footers
            return texts[j]
    return None


def is_roman_numeral(s: str) -> bool:
    """True if the stripped string is a roman numeral (any case), also True for an empty string"""
    roman_numeral_pattern = r"(?i)^(M{0,3})(CM|CD|D?C{0,3})(XC|XL|L?X{0,3})(IX|IV|V?I{0,3})$"
    return bool(re.match(roman_numeral_pattern, s.strip()))


def should_skip_element(text: SectionHeaderItem | ListItem | TextItem) -> bool:
    """True for page headers/footers, footnotes, captions, roman numerals and items of pictures, tables or groups"""
    return any([is_page_footer(text), is_page_header(text), is_roman_numeral(text.text), is_not_running_text(text), is_footnote(text), is_caption(text)])


def get_processed_texts(doc: DoclingDocument) -> list[DocItem]:
    """Text items of the document in their original order, without very short texts and the first bottom note of a page.
    Footnotes and the items following a bottom note are kept in place if longer than 3 characters.
    """
    regular_texts: list[DocItem] = []
    notes: list[DocItem] = []
    processed_pages: set[int] = set()  # Keep track of processed pages
    reached_bottom_notes: bool = False
    same_page_items: list[DocItem] = []
    near_bottom: bool = False
    mislabeled: list[DocItem] = []

    for text_item in doc.texts:
        page_number = text_item.prov[0].page_no

        if page_number not in processed_pages:
            # On new page, so get all items on the current page
            same_page_items = [item for item in doc.texts if item.prov[0].page_no == page_number]
            processed_pages.add(page_number)  # Mark the page as processed
            reached_bottom_notes = False

        if not reached_bottom_notes:
            near_bottom = is_near_bottom(text_item, same_page_items, threshold=0.5)

        if is_too_short(text_item):
            continue
        elif reached_bottom_notes or is_footnote(text_item):
            # NOTE: # workaround to keep paragraphs in correct section
            # issue: some text paragraphs are removed as they get the wrong section_name, this bc they are getting the label reached_bottom_notes=True and thenjust added later to the outp of get_processed_text()
            if len(text_item.text) > 3:
                regular_texts.append(text_item)
            notes.append(text_item)
        elif is_bottom_note(text_item, near_bottom=near_bottom):
            notes.append(text_item)
            reached_bottom_notes = True
        else:
            regular_texts.append(text_item)

        # Check if the DocItem is a SectionHeaderItem. If so, turn it into a TextItem.
        if is_section_header(text_item):
            mislabeled.append(text_item)

    new_texts = regular_texts  # NOTE test without notes, this text that is already added by " workaround to keep paragraphs in correct section "

    return new_texts


##########################  HYPHEN CLEANING SOLO  (keep solo or inc. in DoclingParser class)

## document-wise cleaning

# Module-level caches (private)
_words_list = None
_lemmatizer = None
_stemmer = None


def get_words_list() -> set[str]:
    """Lazily load and cache the NLTK english words list."""
    global _words_list
    if _words_list is None:
        nltk.download("words")
        _words_list = set(nltk.corpus.words.words())
    return _words_list


def get_lemmatizer() -> WordNetLemmatizer:
    """Lazily load and cache the WordNetLemmatizer."""
    global _lemmatizer
    if _lemmatizer is None:
        nltk.download("wordnet")
        _lemmatizer = WordNetLemmatizer()
    return _lemmatizer


def get_stemmer() -> PorterStemmer:
    """Lazily load and cache the PorterStemmer."""
    global _stemmer
    if _stemmer is None:
        _stemmer = PorterStemmer()
    return _stemmer


def is_valid_word(word: str) -> bool:
    """True if the word, its stem, a lemma or a suffix-replaced form (e.g. "-iness" -> "-y")
    is in the English word list of nltk
    """
    words_list = get_words_list()
    stemmer = get_stemmer()
    lemmatizer = get_lemmatizer()

    stem = stemmer.stem(word)
    if word.lower() in words_list or word in words_list:
        return True
    elif stem in words_list or stem.lower() in words_list:
        return True

    # Check all lemmatizations of the word
    for pos in ["n", "v", "a", "r", "s"]:
        lemma = lemmatizer.lemmatize(word, pos=pos)
        if lemma in words_list:
            return True

    # Check for custom lemmatizations
    # noinspection SpellCheckingInspection
    suffixes = {
        "ability": "able",  # testability -> testable
        "ibility": "ible",  # possibility -> possible
        "iness": "y",  # happiness -> happy
        "ity": "e",  # creativity -> create
        "tion": "e",  # creation -> create
        "able": "",  # testable -> test
        "ible": "",  # possible -> poss
        "ing": "",  # running -> run
        "ed": "",  # tested -> test
        "s": "",  # tests -> test
    }
    for suffix, replacement in suffixes.items():
        if word.endswith(suffix):
            stripped_word = word[: -len(suffix)] + replacement
            # Recursively check the modified word; if valid, return the modified form.
            result = is_valid_word(stripped_word)
            if result:
                return result

    return False


def combine_hyphenated_words(p_str: str) -> str:
    """
    Combine hyphenated words if the parts together form a valid word.
    Otherwise, preserve the hyphen (assuming it connects two valid words).
    """

    def replace_dash(match: re.Match[str]) -> str:
        """Replacement of one hyphenated match: unchanged, combined or hyphenated without space"""
        word1, word2 = match.group(1), match.group(2)
        combined = word1.strip() + word2.strip()

        # Keep parts with digits unchanged, e.g. number ranges "100-200", "2010- 2015" or road names "A-1"
        if any(c.isdigit() for c in combined):
            return match.group(0)
        # Keep parts with an uppercase second word unchanged, e.g. proper nouns "Sachsen-Anhalt", "Elbe- Havel" or "pre-War"
        if word2.strip()[0].isupper():
            return match.group(0)
        # If there is a space after the hyphen and the combined word is valid,
        # assume the hyphen was splitting a single word.
        # NOTE: test if it not merges two proper nouns, eg. Sachsen-Anhalt, Elbe-Havel
        if word2.startswith(" ") and is_valid_word(combined) and word2.strip()[0].islower():
            return combined
        # If both parts are valid words on their own, keep them hyphenated.
        elif is_valid_word(word1.strip()) and is_valid_word(word2.strip()):
            return word1.strip() + "-" + word2.strip()
        # Otherwise, if the combined word is valid, return it.
        elif is_valid_word(combined):
            return combined
        # If the combined word starts with a capital letter (likely a proper noun)
        # and the second part isn’t valid on its own, combine them.
        elif combined[0].isupper() and not word2.strip()[0].isupper() and not is_valid_word(word2.strip()):
            return combined

        # Default: assume the hyphen is meant to connect two words.
        return word1.strip() + "-" + word2.strip()

    # Replace any soft hyphen characters with a regular dash.
    p_str = p_str.replace("­", "-")
    # Look for hyphens between word parts (with or without an extra space)
    p_str = re.sub(r"(\w+)-(\s?\w+)", replace_dash, p_str)

    return p_str


##########################  DOCUMENT PROCESSING (parse + clean + save as cleaned markdown)


class _DocProcessing:
    """Shared steps for PDF and HTML sources: clean and merge text pieces, translate to English, combine hyphenated words
    and save with section names as "<filename_stem>_cleaned.md" in output_dir. Already cleaned documents are
    loaded from there instead of being processed again (unless overwrite=True).
    """

    # source languages that can be translated to English (src.models.llm_translate)
    SUPPORTED_LANGUAGES = ["fr", "de", "es", "it", "itc", "nl"]

    def __init__(self, output_dir: Path, min_paragraph_size: int = 50, translate_fn: Callable[[str, str], str] | None = None, overwrite: bool = False) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.min_paragraph_size = min_paragraph_size  # min. number of characters of a paragraph, shorter ones are merged with the next one
        self.overwrite = overwrite
        self._translate_fn = translate_fn  # (src_language, text) -> text, default: src.models.llm_translate.translate_2_english
        self._md_converter = None
        self._language_detector = None

    @property
    def md_converter(self) -> DocumentConverter:
        """Markdown converter, created on first use"""
        if self._md_converter is None:
            self._md_converter = DocumentConverter(allowed_formats=[InputFormat.MD])
        return self._md_converter

    def detect_language(self, text: str) -> str:
        """ISO 639-1 code of the language of text, e.g. "en"
        NOTE langdetect() is sometimes erroneous for short text, eg Luiijf 2010 -> title=en, title.lower=es
        """
        if self._language_detector is None:
            self._language_detector = LanguageDetectorBuilder.from_languages(*Language.all_with_latin_script()).build()
        language = self._language_detector.detect_language_of(text.lower())
        return language.iso_code_639_1.name.lower() if language else "en"

    def cleaned_filepath(self, filename_stem: str) -> Path:
        """Path of the cleaned markdown file of a document"""
        return self.output_dir / f"{filename_stem}_cleaned.md"

    @staticmethod
    def free_memory() -> None:
        """Clean up GPU memory before the next document (translation models)"""
        gc.collect()
        with suppress(ImportError):
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    @staticmethod
    def clean_paragraph(text: str) -> str:
        """Clean a single text piece from whitespace, figure references, abbreviations and URLs"""
        # clean from double whitespace, newlines, etc.
        p_str = clean_text(text)
        # clean from potential figure references
        p_str = remove_figure_references(p_str)
        # replace e.g. and i.e. --> eg and ie to avoid sentence splits
        p_str = re.sub(r"e\.g\.\s+", "eg ", p_str)
        p_str = re.sub(r"i\.e\.\s+", "ie ", p_str)
        # remove URLs, LangExtract tries to open these URLs when they occur in the document text
        return remove_urls(p_str)

    def translate(self, p_str: str, src_language: str) -> str | None:
        """Translate p_str to English (to handle hyphenated words they should be in English).
        Unsupported languages keep the original text, returns None if the translation failed.
        """
        if src_language == "en":
            return p_str
        if src_language not in self.SUPPORTED_LANGUAGES:
            logger.warning(f"Unsupported source language: {src_language}. Continue with extraction on original text")
            return p_str
        if self._translate_fn is None:
            self._translate_fn = lm.translate_2_english
        print(f"Translating {src_language} --> en")
        try:
            return self._translate_fn(src_language, p_str)
        except Exception as e:
            print(f"! Cannot translate text, going to next chunk: {p_str} ({e})")
            return None

    def finalize_paragraph(self, p_str: str, src_language: str) -> str | None:
        """Translate the merged paragraph and combine hyphenated words, None if nothing is left"""
        p_str = self.translate(p_str, src_language)
        if p_str is None:
            return None
        return combine_hyphenated_words(p_str) or None

    def save(self, filename_stem: str, texts: list[str], section_names: list[str]) -> DoclingDocument:
        """Save cleaned paragraphs with their section names as DoclingDocument (markdown)"""
        doclingdoc = DoclingDocument(schema_name="DoclingDocument", version="1.0.0", name="My Custom Document")
        # write text and structural elements (titles, sections, and paragraphs) to doc
        title_node = doclingdoc.add_title(text=filename_stem)
        for text, section_name in zip(texts, section_names):
            section_node = doclingdoc.add_heading(text=section_name, level=1, parent=title_node)
            doclingdoc.add_text(label=DocItemLabel.TEXT, text=text, parent=section_node)
        doclingdoc.save_as_markdown(self.cleaned_filepath(filename_stem))
        return doclingdoc

    def load_or_process(self, filename_stem: str, process_fn: Callable[[], tuple[list[str], list[str]]]) -> DoclingDocument:
        """Load the cleaned markdown file if it exists, otherwise clean the document with process_fn and save it"""
        cleaned_filepath = self.cleaned_filepath(filename_stem)
        if cleaned_filepath.exists() and not self.overwrite:
            print("Cleaned markdown file already exists, loading file")
            return self.md_converter.convert(cleaned_filepath).document

        print(f"Cleaned markdown file does not exist yet. Cleaning document: '{filename_stem}'")
        self.free_memory()
        texts, section_names = process_fn()
        return self.save(filename_stem, texts, section_names)


class PdfProcess(_DocProcessing):
    """Parse PDF documents with OCR (docling), clean them and save them as cleaned markdown files.
    Metadata (authors, year, title) are taken from the filename "<authors> <year> - <title>.pdf".

    usage:
        processor = PdfProcess(output_dir=PARSED_TEXT_DIR)
        docs = processor.process_all(glob(str(Path(DOCS_DIR, "*.pdf"))))
    """

    def __init__(self, output_dir: Path, **kwargs: int | bool | Callable[[str, str], str] | None) -> None:
        super().__init__(output_dir, **kwargs)
        self._parser = None

    @property
    def parser(self) -> DocumentParser:
        """PDF parser with OCR, created on first use"""
        if self._parser is None:
            self._parser = DocumentParser()
        return self._parser

    def process(self, filepath: str | Path) -> DoclingDocument:
        """Cleaned document of one PDF file"""
        filepath = Path(filepath)
        return self.load_or_process(filepath.stem, lambda: self._clean(filepath))

    def process_all(self, filepaths: Iterable[str | Path]) -> dict[str, DoclingDocument]:
        """Process all PDF files, returns the cleaned documents per filename stem"""
        filepaths = list(filepaths)
        docs = {}
        for file_no, filepath in enumerate(filepaths):
            filepath = Path(filepath)
            print(f"\n\n ######## -------- Processing document [{file_no + 1}/{len(filepaths)}]: {filepath.name} -------- ######## \n")
            docs[filepath.stem] = self.process(filepath)
        return docs

    def _clean(self, filepath: Path) -> tuple[list[str], list[str]]:
        """Cleaned paragraphs and their section names of the PDF document"""
        _, _, title = extract_citation_info(filepath.stem)
        title = title.replace(" - ", "").replace("_cleaned", "").strip()
        src_language = self.detect_language(title)

        ## Document converter with OCR
        # NOTE: OCR identifies section titles, footers/headers and page numbers as such (all other standard docling
        # converters return them as BODY not FURNITURE), but partly reads in also figure/table captions and table text
        pdf_doc = self.parser.ocr_converter.convert(source=filepath).document
        ## get only list of Doc.items
        texts = get_processed_texts(pdf_doc)

        texts_clean, section_names = [], []
        combined_paragraph, combined_chars = "", 0
        section_name = ""

        for i, text in enumerate(texts):
            # get next text only when it is not page header/footer
            next_text = get_next_text(texts, i)

            # update section header if the element is a section header
            # TODO: Need a stronger check on section headers that takes top of page into account, etc
            if is_section_header(text):
                section_name = text.text
                continue
            # skip Discussion/Conclusions and References sections
            if is_conclusions_section(section_name) or is_reference_section(section_name):
                continue
            # skip Abstract/Summary
            if is_abstract(section_name) or is_abstract(text.text):
                continue
            if should_skip_element(text):
                continue

            p_str = self.clean_paragraph(text.text)
            p_str_chars = len(p_str)

            # if the paragraph does not end with final punctuation, accumulate it
            if not is_sentence_end(p_str):
                combined_paragraph = combine_paragraphs(combined_paragraph, p_str)
                combined_chars += p_str_chars
                continue

            # p_str ends with a sentence end; decide whether to process or accumulate it
            total_chars = combined_chars + p_str_chars
            if is_section_header(next_text):
                # immediately process if the next text is a section header
                p_str = combine_paragraphs(combined_paragraph, p_str)
                combined_paragraph, combined_chars = "", 0
            elif total_chars < self.min_paragraph_size:
                if next_text is None or not is_page_text(next_text):
                    # end of document or next item is not a text item: process the paragraph even though it is short
                    p_str = combine_paragraphs(combined_paragraph, p_str)
                    combined_paragraph, combined_chars = "", 0
                else:
                    # combine with next paragraph
                    combined_paragraph = combine_paragraphs(combined_paragraph, p_str)
                    combined_chars = total_chars
                    continue
            else:
                # sufficient characters: process the paragraph and reset the accumulator
                p_str = combine_paragraphs(combined_paragraph, p_str)
                combined_paragraph, combined_chars = "", 0

            p_str = self.finalize_paragraph(p_str, src_language)
            if p_str:
                texts_clean.append(p_str)
                section_names.append(section_name)

        return texts_clean, section_names


class HtmlProcess(_DocProcessing):
    """Fetch HTML documents (web pages) from their URL, clean them and save them as cleaned markdown files.
    The metadata of the documents are given by a csv file (e.g. text_sources_html.csv) with the columns
    Authors, Year, Title and URL; the cleaned files are named "<Authors> <Year> - <Title>_cleaned.md".

    usage:
        processor = HtmlProcess(Path(DOCS_DIR, "text_sources_html.csv"), output_dir=Path(PARSED_TEXT_DIR, "html_parsed"))
        docs = processor.process_all()
    """

    META_COLUMNS = ["Authors", "Year", "Title", "URL"]

    def __init__(self, meta_filepath: str | Path, output_dir: Path, **kwargs: int | bool | Callable[[str, str], str] | None) -> None:
        super().__init__(output_dir, **kwargs)
        self.meta = pd.read_csv(meta_filepath)
        missing = set(self.META_COLUMNS) - set(self.meta.columns)
        assert not missing, f"columns {missing} missing in {meta_filepath}"

    @staticmethod
    def filename_stem(authors: str, year: int | str, title: str) -> str:
        """Filename stem "<authors> <year> - <title>" of a document"""
        return f"{str(authors).strip()} {year} - {str(title).strip()}"

    def process(self, authors: str, year: int | str, title: str, url: str) -> DoclingDocument:
        """Cleaned document of one web page"""
        filename_stem = self.filename_stem(authors, year, title)
        return self.load_or_process(filename_stem, lambda: self._clean(str(title), url))

    def process_all(self) -> dict[str, DoclingDocument]:
        """Process all documents of the metadata csv, returns the cleaned documents per filename stem.
        Documents which cannot be fetched are skipped.
        """
        docs = {}
        for row in self.meta.itertuples():
            print(f"\n\n ######## -------- Processing document [{row.Index + 1}/{len(self.meta)}]: {row.Title} -------- ######## \n")
            try:
                docs[self.filename_stem(row.Authors, row.Year, row.Title)] = self.process(row.Authors, row.Year, row.Title, row.URL)
            except Exception as e:
                logger.warning(f"! Cannot process {row.URL}: {type(e).__name__}: {e}")
        return docs

    @staticmethod
    def fetch_paragraphs(url: str) -> list[str]:
        """Text pieces of the web page, only within the main/article section (excludes comments, side-bar text etc.)"""
        # NOTE: better detection of comments, etc when reading from url, instead of locally stored html file
        resp = urllib3.request("GET", url)
        tree = html.fromstring(resp.data)
        main = tree.xpath("//main | //article")
        root = main[0] if main else tree

        texts = []
        for p in root.xpath(".//p[normalize-space()]"):
            p_text = " ".join(p.itertext()).replace("\n", " ").strip()
            # remove non-sentences in html text
            if len(p_text.split()) < 3:
                continue
            texts.append(p_text)

        # handle html where ".//p[normalize-space()]" did not work, eg. Containerlift 2024, Reuter 2021
        if not texts:
            for p_text in tree.xpath(r"//p/text()|.//b | .//strong|.//i | .//em"):
                if isinstance(p_text, str):
                    texts.append(p_text.strip())
                elif isinstance(p_text, HtmlElement):
                    texts.append("".join(p_text.itertext()))
        return texts

    def _clean(self, title: str, url: str) -> tuple[list[str], list[str]]:
        """Cleaned paragraphs and their (empty) section names of the web page"""
        src_language = self.detect_language(title)

        texts_clean = []
        combined_paragraph, combined_chars = "", 0

        for text in self.fetch_paragraphs(url):
            p_str = self.clean_paragraph(text)
            p_str_chars = len(p_str)

            # if the paragraph does not end with final punctuation, accumulate it
            if not is_sentence_end(p_str):
                combined_paragraph = combine_paragraphs(combined_paragraph, p_str)
                combined_chars += p_str_chars
                continue

            total_chars = combined_chars + p_str_chars
            if total_chars < self.min_paragraph_size:
                # combine with next paragraph
                combined_paragraph = combine_paragraphs(combined_paragraph, p_str)
                combined_chars = total_chars
                continue
            # sufficient characters: process the paragraph and reset the accumulator
            p_str = combine_paragraphs(combined_paragraph, p_str)
            combined_paragraph, combined_chars = "", 0

            p_str = self.finalize_paragraph(p_str, src_language)
            if p_str:
                texts_clean.append(p_str)

        # HTML pages have no section headers
        return texts_clean, [""] * len(texts_clean)
