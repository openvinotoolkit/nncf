# Copyright (c) 2026 Intel Corporation
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#      http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from typing import TypeVar

import nncf
from nncf.common.logging.track_progress import track
from nncf.common.utils.api_marker import api
from nncf.telemetry import tracked_function
from nncf.telemetry.events import NNCF_CATEGORY
from nncf.telemetry.extractors import FunctionCallTelemetryExtractor

BASE_VOCAB_SIZE = 12000

TModel = TypeVar("TModel")
TTokenizer = TypeVar("TTokenizer")


@api(canonical_alias="nncf.data.generate_text_data")
@tracked_function(
    category=NNCF_CATEGORY,
    extractors=[
        FunctionCallTelemetryExtractor("nncf.data.generate_text_data"),
    ],
)
def generate_text_data(
    model: TModel,
    tokenizer: TTokenizer,
    seq_len: int = 32,
    dataset_size: int = 128,
    unique_tokens_lower_limit: int = 5,
    seed_texts: list[str] | None = None,
) -> list[str]:
    """
    Generates text dataset based on the model output.

    Since the model is required to be the instance of the PreTrainedModel
    and the tokenizer is required to be the instance of the PreTrainedTokenizerBase,
    environment must have `transformers` & `torch` modules installed to run this method.

    :param model: Model instance.
    :param tokenizer: Tokenizer instance.
    :param seq_len: Sequence length for generation.
    :param dataset_size: Size of the data.
    :param unique_tokens_lower_limit: Minimal number of unique characters in a generated sample.
    :param seed_texts: Optional list of texts to start the generation from, e.g. a few words in the target language.
        The texts are used one after another in a cycle, one text per generated sample. The seed texts themselves
        are not included in the returned data. If None, the generation starts from single token ids that are evenly
        distributed over the vocabulary.
    :return: List of the text data ready to use.
    """
    try:
        import torch
    except ImportError as exc:
        msg = "torch is required in order to generate text data: `pip install torch`."
        raise nncf.ModuleNotFoundError(msg) from exc

    try:
        from transformers import GenerationMixin
        from transformers import PreTrainedTokenizerBase
        from transformers.utils import logging

        logging.set_verbosity_error()
    except ImportError as exc:
        msg = "transformers is required in order to generate text data: `pip install transformers`."
        raise nncf.ModuleNotFoundError(msg) from exc

    if not isinstance(model, GenerationMixin):
        msg = "Model should be instance of the `transformers.GenerationMixin`."
        raise nncf.ValidationError(msg)

    if not isinstance(tokenizer, PreTrainedTokenizerBase.__bases__):
        msg = "tokenizer should be instance of the `transformers.PreTrainedTokenizerBase`."
        raise nncf.ValidationError(msg)

    if seed_texts is not None and (
        len(seed_texts) == 0 or not all(isinstance(text, str) and text.strip() for text in seed_texts)
    ):
        msg = "seed_texts should be a non-empty list of non-empty strings."
        raise nncf.ValidationError(msg)

    generated_data: list[str] = []

    vocab_size_names = ["padded_vocab_size", "vocab_size"]
    vocab_size = BASE_VOCAB_SIZE
    for vocab_size_name in vocab_size_names:
        if hasattr(model.config, vocab_size_name):
            vocab_size = getattr(model.config, vocab_size_name)

    step_num = max(1, vocab_size // dataset_size)
    ids_counter = 0
    seed_ids = None
    if seed_texts is not None:
        seed_ids = [tokenizer(text, return_tensors="pt")["input_ids"] for text in seed_texts]

    with track[None](total=dataset_size, description="Generating text data") as pbar:
        while len(generated_data) < dataset_size:
            # Creating the input for pre-generate step
            if seed_ids is None:
                input_ids = torch.tensor([[ids_counter % vocab_size]]).to(model.device)
            else:
                input_ids = seed_ids[ids_counter % len(seed_ids)].to(model.device)

            # The generation limits count the input tokens, so they are shifted by the input length.
            # For the single token input the limits are seq_len // 2 and seq_len + seq_len // 2.
            prep_max_length = input_ids.shape[1] + seq_len // 2 - 1

            # Collecting data from the pre & post generate steps
            outputs_prep = model.generate(input_ids, do_sample=False, max_length=prep_max_length)
            outputs_post = model.generate(outputs_prep, do_sample=True, max_length=prep_max_length + seq_len)
            gen_text = tokenizer.batch_decode(outputs_post[:, outputs_prep.shape[1] :], skip_special_tokens=True)

            if len(set(gen_text[0])) < unique_tokens_lower_limit:
                ids_counter += 1
                continue

            ids_counter += 1 if seed_ids is not None else step_num

            pbar.update(advance=1)
            generated_data.extend(gen_text)

    return generated_data
