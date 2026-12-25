# LoraWildcardSelector Node

The `LoraWildcardSelector` is an improved version of [`LoraWildcardSource`](LORA_WILDCARD_SOURCE.md). It reads the same files, applies the LoRAs in the same way and gives the same outputs, with simpler controls: instead of `mode` and `seed`, ComfyUI's own *control after generate* acts directly on the `lora_wildcard` dropdown. It is registered under its own name so that workflows saved with `LoraWildcardSource` keep their widgets and values.

The dropdown always shows a real entry of the file, and the workflow saves the name of that entry instead of a number.

## Choosing the entry of the next run

| Control | Next entry |
|---|---|
| **fixed** (default) | The same one. |
| **increment** | The next one. It stays on the last entry at the end of the list. |
| **increment-wrap** | The next one, and the first one again after the last. |
| **decrement** | The previous one. It stays on the first entry. |
| **randomize** | One at random. |

The control belongs to the ComfyUI interface:

- By default it changes the dropdown after the run is queued, so the dropdown then shows the entry of the next run. Set *Widget control mode* to `before` in the ComfyUI settings to change it just before queueing instead. The `name` output always gives the entry that was applied.
- The text field below the dropdown (`control_filter_list`) limits the control to the entries containing that text, or matching it when written as `/regex/`.
- It does not run for prompts sent through the API. Send the entry you want in `lora_wildcard`.

Use `LoraWildcardSource` when the choice has to come from a seed.

## Inputs

- **model** (MODEL): The input model.
- **clip** (CLIP): The input CLIP model.
- **category** (COMBO): The text file names (categories) in the configured directory. Changing it refreshes the entries.
- **lora_wildcard** (COMBO): The LoRA entry to apply. If it is no longer in the file, execution reports the missing selection instead of silently choosing another one.
- **all_entries** (BOOLEAN): Runs every entry of the dropdown in one go, ignoring the selected one and the filter.
- **strength** (FLOAT): Overrides the model and CLIP weights of the primary LoRA of the entry, as in `LoraWildcardSource`.
- **base_prompt** (STRING): The base prompt. A category without entries encodes it alone.

Every entry of the dropdown can be reached by the control and by `all_entries`, including those with negative, dual or no weights, which the automatic modes of `LoraWildcardSource` skip.

## Outputs

The same as [`LoraWildcardSource`](LORA_WILDCARD_SOURCE.md#outputs): `model`, `clip`, `conditioning`, `text`, `lora_name` and `name`.
