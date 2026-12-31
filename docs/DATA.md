# Contribute training data

CrowdGPT trains on volunteers' computers, but the text it learns from is picked and reviewed by hand.

The current model, Crowd-v1.7, reads from [CrowdGPT/CrowdGPT-v2-600B](https://huggingface.co/datasets/CrowdGPT/CrowdGPT-v2-600B) on Hugging Face. Some solo tasks also read from a math set, [CrowdGPT/CrowdGPT-v2-MathMix-10B](https://huggingface.co/datasets/CrowdGPT/CrowdGPT-v2-MathMix-10B).

## The format

The text is stored already turned into tokens, so clients don't download raw text or run a tokenizer.

- Files are `chunks/chunk_XXXX.bin`, about 400 MB each and some 3,000 of them.
- Each file is a flat list of `uint16` token ids, packed one after another.
- The tokenizer is Crowd-v1.7's own, with 65,536 tokens. It is in the dataset's `tokenizer/` folder.
- Clients never download a whole file. They fetch 10 MB slices with HTTP range requests and cut them into samples of 4,096 tokens.

## Is a .bin file safe?

Yes. It is only numbers, so it can't run anything the way a `.py` or `.exe` file can. What matters is the text behind the numbers, and that is checked before it is added.

## How to give text

Send plain text through the form at https://crowdgpt.net/give-text/, or open a pull request with `.txt` files on [Vxtzq/CrowdGPT-Pending](https://huggingface.co/datasets/Vxtzq/CrowdGPT-Pending). You don't have to tokenize anything.

Good to send are your own writing, public domain books and documents, and text under an open licence. Please don't send anything with private people's names, addresses or messages, other people's work without permission, or hateful or malicious text.

Everything is read before it is used. Accepted text is tokenized and added to the public dataset later.
