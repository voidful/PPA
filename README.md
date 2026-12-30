# PPA · Prompt Pool Agent

Compare **two prompts for the same question** before loading a model. From this directory, run the preview with Python 3.8+ and its standard library. It works offline and writes only to the terminal.

```sh
python3 preview.py --ids 2 4 --question "I have 7 books and get 5 more. How many do I have?"
```

Both inputs start with the same system message, `You are a helpful assistant.` The user messages differ only in their first line.

| ID | Strategy | User message |
| --- | --- | --- |
| 2 | Direct answer | Answer Directly.<br>I have 7 books and get 5 more. How many do I have? |
| 4 | Decomposition | Break this down.<br>I have 7 books and get 5 more. How many do I have? |

[Generation](generate_data_llama3_8b.py) · [vLLM generation](generate_data_llama3_8b_vllm.py) · [Preview tests](test_preview.py)

### 中文範例

選 2 號「直接作答」和 4 號「拆解問題」，比較同一題的兩份輸入。保留提示原本的英文，每段提示後換行接上中文題目。

```sh
python3 preview.py --ids 2 4 --question "小禾有 7 本書，又收到 5 本。共有幾本？" --json
```

只會產生輸入，無須下載模型。換成自己的問題時，可從標準輸入讀入多行文字。

### Choose templates and export

```sh
python3 preview.py --list
python3 preview.py --list --json
printf 'x + 5 = 12\nFind x.\n' | python3 preview.py --ids 4 2 --stdin --json > pair.json
```

- The numbers 1–24 follow `POOL` in [pool.py](pool.py). The experimental `POOL2` is separate. Review each template before use, as some include role-play or instructions that change the task.
- `--json` gives an array in the requested order. Each comparison item has `id` and `messages`, ready to pass to a tokenizer's chat template. Each listing item has `id` and `prompt`. Save the actual messages alongside your results in case the pool order changes.
- Use one question source. `--stdin` removes one final newline. Empty questions, repeated IDs and out-of-range IDs exit with status 2.
- The preview shares its message builder with the three `generate_data_*.py` scripts. It stops before tokenization, generation and scoring. The generation scripts start model and dataset work at module load and can write local files. Review their dependencies, model access and output paths before running them.

To check the offline behavior, run `python3 -m unittest test_preview`.
