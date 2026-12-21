---
name: perforatedai
description: "Expert in PerforatedAI library for adding artificial dendrites to PyTorch neural networks. Triggers: 'Perforate my model' (start interactive setup), 'debug my perforated model' (debug/optimize existing integration), 'load my perforated model for inference' (deploy trained models), 'export my perforated model' (ONNX/TFLite/TorchScript export). Also use when: debugging dendrite training, configuring PAI settings, troubleshooting dendrite issues, working with PAINeuronModule or PAIDendriteModule. For analyzing completed training results, use the perforatedai-analyze skill."
---

⛔ **INTERACTIVE SKILL — Auto mode does NOT apply here. Every `Ask:` is a hard gate. Do not write any code, make any choices, or advance to the next step until the user has answered. NEVER substitute your own judgment for a user answer.**

# PerforatedAI Dendrite Network Skill

## Available Resources

This skill references the following resources in the PerforatedAI repository on GitHub:
- **API Documentation**: [api/](https://github.com/PerforatedAI/PerforatedAI/tree/main/api) - All API guides and references
- **Source Code**: [perforatedai/](https://github.com/PerforatedAI/PerforatedAI/tree/main/perforatedai) - Complete PerforatedAI library implementation
- **Examples**: [examples/](https://github.com/PerforatedAI/PerforatedAI/tree/main/examples) - Working code examples for various architectures

Feel free to reference these when helping users debug or understand implementation details.

## Entry Points

### 1. "Perforate my model" - Interactive Setup

When the user says **"Perforate my model"**, start the interactive setup process.

**First, check if PAI is already partially integrated:**

Ask for their training script path, then read it and check for:
- PAI imports: `from perforatedai import globals_perforatedai as GPA` and `utils_perforatedai as UPA`
- Configuration calls: `GPA.pc.set_*` functions
- Model initialization: `UPA.perforate_model()` call
- Optimizer setup: `GPA.pai_tracker.setup_optimizer()` or `set_optimizer_instance()`
- Training loop: `GPA.pai_tracker.add_validation_score()` call

**If PAI integration is already present:**

Tell them: "I see you already have some PerforatedAI integration! Let me check what's complete and what's missing..."

Analyze what's been done and report:
- ✅ Completed steps (e.g., "Imports added", "Configuration set", "Model initialized")
- ❌ Missing steps (e.g., "Optimizer setup missing", "Training loop not updated")

Then ask: "Would you like me to:
1. Complete the missing integration steps
2. Debug/optimize your existing setup (say 'Debug my perforated model')
3. Start fresh with a different approach"

Based on their choice:
- **Option 1**: Continue from the first incomplete step
- **Option 2**: Jump to the "Debug My Perforated Model" workflow below
- **Option 3**: Confirm they want to replace existing code, then start from Step 1

**If no PAI integration found:**

Proceed with Step 1 below.

### Prerequisites: Install PerforatedAI Packages

Before doing anything else, install `perforatedai`. A second optional package, `perforatedbp`, is also available but **requires a license**.

**Ask the user:**

> "To get started, you'll need to install the core `perforatedai` package:
>
> ```bash
> pip install perforatedai
> ```
>
> There is also an optional `perforatedbp` package that enables **Perforated Backpropagation** — an optimized training algorithm that can produce larger accuracy, compression, and data-efficiency gains. It is **not open-source** and requires a separate license, which you can request for free at https://www.perforatedai.com/contact.
>
> Would you like to install only `perforatedai` (open-source, works standalone), or both `perforatedai` and `perforatedbp`?"

**→ STOP. Wait for the user's answer before reading further.**

**Wait for their answer, then:**

- **If open-source only:** Run `pip install perforatedai` and confirm it completed without errors.
- **If both:** run `pip install perforatedai perforatedbp` and confirm both completed without errors.

Confirm the install completed without errors before continuing.

### Step 1: Discovery

#### 1.1 Get Training Script and Analyze Model

**Ask:** "What's the path to your training script?"

**→ STOP. Wait for the user's answer before reading further.**

- If they provide a path: Read the script and analyze it to determine:
  - Model architecture type (CNN, Transformer, ResNet, Custom, etc.)
  - Model version/size (e.g., ResNet18 vs ResNet50, GPT2-small vs GPT2-large)
  - Input dimensions and data format
  - Training loop structure
  - Optimization metric being used
  - Whether the script has configurable model selection (command-line arguments for model, architecture parameters, etc.)
  
- If they say they don't have a script yet: Tell them:
  > "PerforatedAI is an optimization tool for existing models. Please build an initial training setup first and get a baseline working before integrating dendrites. Once you have a working training script, come back and say 'Perforate my model' to add dendritic optimization."
  
  Then stop - do not proceed with integration.

#### 1.2 Check for Library-Managed Training

**Before proceeding with the standard integration steps, check whether the user's script uses a training library that requires a different integration path.**

Look for these patterns in their script:

- **HuggingFace Transformers Trainer**: imports of `Trainer` or `TrainingArguments` from `transformers`, or a call to `trainer.train()`
- **PyTorch Lightning**: imports of `pl.LightningModule`, `pl.Trainer`, or `lightning.pytorch`

**If you find HuggingFace Trainer usage:**

Tell them: "I see your script uses the HuggingFace `Trainer`. The PAI integration is slightly different when using Trainer — PAI's transformers library handles several things automatically that you'd otherwise do manually."

**IMMEDIATELY load and follow the library skill:**

Load the sibling skill **perforatedai-libraries-transformers** (installed alongside this one) and follow it in full. If your agent cannot load it by name, read the entire file from:

```
https://github.com/PerforatedAI/PerforatedAI/blob/main/skills/perforatedai-libraries-transformers/SKILL.md
```

**Follow every step in that skill. Do NOT continue with steps 1.2 onward in this skill.**

---

**If you find PyTorch Lightning usage:**

Tell them: "I see your script uses PyTorch Lightning. PAI has specific integration requirements for Lightning modules. Please check `examples/libraryexamples/pytorch_lightning/` for reference examples, and refer to the standard PAI API steps below with special attention to placing `add_validation_score` inside your `validation_epoch_end` hook."

Then continue with step 1.2 below — the standard integration steps apply, but flag to the user that optimizer setup goes through Lightning's `configure_optimizers` and the restructuring block goes in `validation_epoch_end`.

---

**If neither is found:** proceed normally with step 1.2.

---

#### 1.3 Ask About Optimization Goal

**Ask:** "What are you optimizing for?"

**→ STOP. Wait for the user's answer before reading further.**

Options:
- **1 - Accuracy / Loss / Decision Making / Data Efficiency** - Improve model performance metrics.  Also select this if data improved scores on a smaller dataset is your goal.
- **2 - Parameter Efficiency / Model Size** - Reduce parameters while maintaining performance

Based on their answer:

**If Accuracy/Loss/Decision Making:**
- Proceed to Step 2 with standard dendrite growth settings (maximize metric or minimize loss)

**If Efficiency/Model Size:**
- **Educate them first:** "Important: Dendrites ADD parameters to your model, but they do so more efficiently than traditional approaches. To optimize for efficiency with PerforatedAI, you should start with a smaller base model and then add dendrites strategically.  This will allow you to achieve better performance than a larger model with fewer parameters. Let's work together to find the right balance for your use case."

- **Based on your earlier analysis of their training script, determine if model selection is configurable:**
  - Does it have command-line arguments that specify model architecture, variant, or size (e.g., `--model`, `--arch`, `--model_name`, `--resnet_version`, `--width`, `--depth`, `--num_heads`, `--num_layers`, `--hidden_dim`)?
  - Does it have config files that specify model architecture or size parameters?
  - Or is the model hardcoded in the script?

- **Then proceed based on what you find:**

  **If model IS configurable (has --model, --arch, or config arguments):**
  - **ASK what they're currently using, tailored to what's configurable:**
    - If they have `--model` or `--arch` argument: "I see your script has a `--model` argument. What model are you currently using?"
    - If they have architecture size parameters (e.g., `--width`, `--depth`, `--num_heads`, `--num_layers`): "I see your script supports configurable architecture. What are your current settings? (e.g., width, depth, number of heads/layers)"
    - If they have both model selection AND size parameters: "I see your script supports different configurations. What model and settings are you currently using? (e.g., model name, width, depth, number of layers/heads)"
  - **→ STOP. Wait for the user's answer before reading further.**
  
  **If model is NOT configurable (hardcoded in script):**
  - **Analyze the code** to identify what model they're using
  - Tell them: "I can see you're using [ModelName] in your script."
  - Proceed directly based on what you found (no need to ask)

- **Then determine the path based on their model (🚨 CRITICAL: For efficiency, the model MUST be smaller - always recommend downsizing):**

  **For Pretrained Models (e.g., ResNet50, BERT-base, GPT2-medium):**
  
  **If they're using a larger variant within a model family (ResNet50, ResNet34, BERT-base, GPT2-medium, etc.):**
  - Tell them: "You're using [ModelName]. To optimize for efficiency, I have two options for you.
    
    Important: Dendritic optimization often allows a smaller architecture to achieve the accuracy goals you would have previously needed the larger model for. The dendrites add targeted capacity exactly where needed, making efficient architectures surprisingly powerful.
    
    **Option 1: Smaller variant in the same family**
    - ResNet50 → ResNet18 + dendrites (or ResNet34 as intermediate step)
    - ResNet34 → ResNet18 + dendrites
    - BERT-base → BERT-small or DistilBERT + dendrites
    - GPT2-medium → GPT2-small + dendrites
    
    **Option 2: Switch to a more efficient architecture type**
    - ResNet50/34 → MobileNetV2 or EfficientNet-B0 + dendrites
    - BERT-base → DistilBERT + dendrites
    - ViT-Base → MobileViT or EfficientNet + dendrites
    
    Which would you like to try?"
  
  - **→ STOP. Wait for the user's answer before reading further.**
  
  - **After they choose**, make the appropriate changes:
    - **If model was configurable via arguments:** Modify their script's default argument or tell them which argument to change
    - **If model was hardcoded:** Modify their script to load the chosen model
  
  - **After making changes, tell them:**
    "I've updated your script to use [ChosenModel]. Before we add dendrites, please run a quick training test to confirm it loads correctly and trains without errors. This smaller model will have lower accuracy initially, which is expected. Dendrites will help recover performance."
  
  - **→ STOP. Wait for the user's confirmation before proceeding to Step 2.**
  
  **If they're already using the smallest variant within their model family (ResNet18, BERT-small, GPT2-small, etc.):**
  - Tell them: "You're using [CurrentModel], which is the smallest in its family. For maximum efficiency, I recommend switching to a fundamentally more efficient architecture type and adding dendrites.
    
    Important: Dendritic optimization often allows a smaller, more efficient architecture to achieve the accuracy goals you would have previously needed a larger model for. The dendrites add targeted capacity exactly where needed.
    
    Recommended switches:
    - ResNet18 → MobileNetV2 or EfficientNet-B0 + dendrites
    - BERT-small → DistilBERT + dendrites
    - ViT-Small → MobileViT or EfficientNet + dendrites
    
    Would you like to make this switch?"
  
  - **→ STOP. Wait for the user's answer before reading further.**
  
  - **If they agree**, make the appropriate changes:
    - **If model was configurable via arguments:** Modify their script's default argument or tell them which argument to change
    - **If model was hardcoded:** Modify their script to load the more efficient architecture
  
  - **After making changes, tell them:**
    "I've updated your script to use [MoreEfficientArchitecture]. Before we add dendrites, please run a quick training test to confirm it loads correctly and trains without errors. This architecture is designed for efficiency and will have lower accuracy initially. Dendrites will help recover performance."
  
  - **→ STOP. Wait for the user's confirmation before proceeding to Step 2.**
  
  **For Custom Models:**
  - **First, check if configuration is via arguments or hardcoded:**
    - Look for command-line arguments like `--num_layers`, `--hidden_dim`, `--width`, `--depth`, `--num_heads`, `--embed_dim`, etc.
    - Look for config file options for these settings
    
  - **If configurable via arguments/config:**
    - **ASK about their current configuration:** "What are your current model settings? For example, how many layers are you using? What are the hidden dimensions or channel counts?"
    - **→ STOP. Wait for the user's answer before reading further.**
    
  - **If hardcoded:**
    - Analyze their model architecture to identify:
      - Number of layers (depth)
      - Hidden dimensions/channels (width)
    - Tell them: "I can see your model has [X] layers with hidden dimension [Y]."
  
  - **After understanding their current settings**, tell them: "To optimize for efficiency, let's make your model smaller first, then add dendrites.
    
    Important: Dendritic optimization often allows a smaller architecture to achieve the accuracy goals you would have previously needed a larger model for. The dendrites add targeted capacity exactly where needed, making smaller models surprisingly powerful.
    
    We can:
    - Reduce layer count (make it shallower)
    - Reduce hidden dimensions/channels (make it less wide)
    - Both"
  
  - Ask: "Would you like to reduce depth (fewer layers), width (fewer channels/neurons), or both? And what values would you like to use?"
  
  - **→ STOP. Wait for the user's answer before reading further.**
  
  - **After they specify what they want**, implement the changes based on their code structure:
  
    **If they already have configurable width/depth parameters:**
    - Identify where these are set (config file, command-line args, hardcoded values)
    - Update them to the values they specified. For example:
      - `hidden_dim=512` → `hidden_dim=256`
      - `num_layers=12` → `num_layers=6`
    - Tell them what you changed
    
    **If they have command-line arguments but not for width/depth:**
    - Add new command-line arguments for the parameters they want to adjust
    - Example: Add `--hidden_dim`, `--num_layers`, `--num_channels`, etc.
    - Set defaults to the values they specified
    - Update their model instantiation to use these new arguments
    - Tell them what you changed
    
    **If they don't have command-line arguments:**
    - Add configurable settings at the top of their script or in a config section
    - Example:
      ```python
      # Model configuration (adjust these for efficiency)
      NUM_LAYERS = 6  # Original: 12
      HIDDEN_DIM = 256  # Original: 512
      NUM_CHANNELS = 32  # Original: 64
      ```
    - Update their model definition to use these variables instead of hardcoded values
    - Tell them what you changed
  
  - **Before proceeding to Step 2:**
    - Tell them: "I've updated your model to be smaller. Before we add dendrites, please run your training script now to confirm:
      1. Training runs without errors
      2. The model is indeed smaller (check parameter count)
      3. Accuracy is somewhat lower than your original model (expected)
      
      This establishes a baseline. After we add dendrites, we'll aim to recover or exceed your original accuracy with this more efficient architecture."
    
    - Wait for them to confirm they've tested the smaller model before proceeding to dendrite integration

### Step 2: Add Imports

Add these imports at the top of their training script:

```python
from perforatedai import globals_perforatedai as GPA
from perforatedai import utils_perforatedai as UPA
```

These are the same for all model types. Make the change in their file.

### Step 3: Configure PAI Settings

⛔ **STOP. DO NOT WRITE ANY CODE YET. DO NOT CHOOSE MODULES. DO NOT PROCEED PAST THIS BOX WITHOUT COMPLETING IT.**

**NEVER choose modules yourself or substitute a default config in place of the TUI. If you cannot launch the TUI, tell the user and stop. Do not proceed with module selection of any kind without the user completing the TUI.**

#### Step 3a: Launch the interactive TUI to configure module targets

Do this yourself:

1. **Find the right Python interpreter.** Try `which python3` first. If `import perforatedai` or `import matplotlib` fails, search for a working one: check conda/venv environments (`conda env list`, `ls ~/miniconda3/envs/*/bin/python3`, `ls ~/anaconda3/envs/*/bin/python3`), then try each until one imports both `perforatedai` and `matplotlib` without errors. Use that interpreter for all remaining steps.

2. **Write `/tmp/pai_configure.py`** that sets `os.environ["PAI_CONFIG_MODE"] = "1"`, instantiates the model with the same constructor args as the training script, calls `UPA.export_model_structure(model)`, then calls `CPA.set_perforation_targets(model)`. Always use `from perforatedai import configure_perforatedai as CPA` and `from perforatedai import utils_perforatedai as UPA` — never import `configure_perforatedai` as a top-level module. **Before calling `CPA.set_perforation_targets`, call `GPA.pc.set_save_name("<save_name>")` using the same `save_name` you will pass to `perforate_model()` in the training script.** This ensures the TUI writes its config to `<save_name>/<save_name>_config.json`, which is the path you will reference in Step 7.

3. **Test the script first.** Run `<python> /tmp/pai_configure.py 2>&1` without a terminal. It will print a warning about no interactive terminal and exit — that is expected. Fix any import or dependency errors before proceeding. Do not move on until the script exits cleanly (warning only, no traceback).

4. **Open a terminal and launch it.** Work through this list in order, moving to the next only if the previous fails:
   - **tmux**: if `$TMUX` is set or `tmux ls` succeeds, run `tmux new-window "<python> /tmp/pai_configure.py"`. Check `/tmp/pai_tui_open` appears within 5s to confirm it opened.
   - **gnome-terminal**: run `DISPLAY=:0 DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/$(id -u)/bus gnome-terminal -- <python> /tmp/pai_configure.py &`. Wait 5s and check `/tmp/pai_tui_open`. If it doesn't appear, check `ps aux | grep pai_configure` — if the process is running but the file is missing, gnome-terminal opened but the script crashed; re-examine the script. If the process is not running at all, gnome-terminal failed to spawn it.
   - **Other terminal emulators**: try `konsole`, `xfce4-terminal`, `lxterminal`, `kitty`, `alacritty`, `wezterm` in that order — `<emulator> -e <python> /tmp/pai_configure.py &`. Check `/tmp/pai_tui_open` after each.
   - **xterm**: try `DISPLAY=:0 xterm -e <python> /tmp/pai_configure.py &` and check `/tmp/pai_tui_open`.
   - **New tmux session**: if no terminal emulator works but a display exists, start a new tmux session: `tmux new-session -d -s pai_config "<python> /tmp/pai_configure.py"` then `tmux attach -t pai_config` via the user's terminal won't work directly — instead tell the user: "Please run `tmux attach -t pai_config` in any terminal window you have open."
   - **Last resort — SSH without display**: only if `$DISPLAY` is unset and tmux is unavailable, tell the user: "It looks like you're in a headless SSH session without tmux. Please either run `tmux` first (then come back and I'll open the menu automatically), or run this command in your terminal: `<python> /tmp/pai_configure.py`"

5. **Confirm the TUI is open.** Once a launch method succeeds, poll: `for i in $(seq 10); do sleep 1; [ -f /tmp/pai_tui_open ] && echo "open" && break; done`. If `open` prints, tell the user: "Config menu confirmed open." If it never appears after 10s, go back to step 4 and try the next terminal emulator.

6. **Once confirmed open**, tell the user: "Use `p`/`t` to mark modules, press `s` → **Save config and exit** when done, and `?` for additional settings and instructions. Come back here once it closes.
   > **Why:** Claude has not been trained on dendrites, and this skill does not have a perfect template for every model architecture. Human intuition with our config menu is almost always better for this initial step — you can see the full module tree, understand what each layer does in context, and make an informed call. We've seen module choices made by hand with the menu outperform generic templates consistently. As an initial reccomendation, perforate only modules closer to the output of the network to get started.  Additionally, track all other modules and follow the reccomendations provided within the configuraiton menu."

7. **After they confirm the config saved**, add `config_file="<save_name>/<save_name>_config.json"` to their `perforate_model()` call as the only change to their script, where `<save_name>` is the value passed to `GPA.pc.set_save_name()` in the configure script (and the same value used in `perforate_model()`'s `save_name=` argument).

#### Step 3b: Offer to install the pai-model-viewer plugin to visually confirm the setup

Ask the user: "Would you like me to install the PAI model viewer plugin? It opens a side pane showing the full module tree color-coded by role (teal = perforated, gray = tracked, amber = plain) so you can visually confirm the configuration before the first training run."

**→ STOP. Wait for the user's answer before reading further.**

If they say yes, install it yourself:

```bash
claude plugin install pai-model-viewer --marketplace PerforatedAI/PerforatedAI
```

The marketplace manifest lives at `.claude-plugin/marketplace.json` in the PerforatedAI repo root — do not create a new one.

Then point the plugin at the config file using `claude plugin configure`:

```bash
echo '{"configPath": "<save_name>/<save_name>_config.json"}' | claude plugin configure pai-model-viewer@perforatedai --values-stdin
```

After running that, tell the user:

> "The plugin is installed, but it only loads at session start. Please restart Claude now:
> 1. Kill this Claude session
> 2. Run `claude --continue` to resume exactly where we left off
> 3. Once back, tell me you're back so I can open the visualizer and confirm the config loaded correctly
> 4. Then confirm the module tree looks correct and we'll continue"

**→ STOP. Wait for the user to say they're back after restarting.**

When they return, ask the user to type `/pai-model-viewer` directly in the Claude Code prompt — this is a slash command that must be entered by the user; running it via Bash (e.g. `claude /pai-model-viewer`) opens a separate subprocess and will NOT show the pane in the current session. Once they've run it, tell them what the pane should show (which modules are perforated/tracked/plain, based on the config file) and ask them to confirm it matches their intent.

**→ STOP. Wait for the user to confirm the configuration looks correct before reading further.**


Based on the analyzed model type, add the appropriate configuration **before** model initialization in their script:

#### For CNN/Vision Models

Add this configuration:

```python
# PAI Configuration for CNNs
GPA.pc.set_testing_dendrite_capacity(True)  # Debugging flag - start with True
GPA.pc.set_module_names_to_perforate(["Conv2d", "Linear"])
GPA.pc.set_output_dimensions([-1, 0, -1, -1])  # [batch, channels, height, width]
```

#### For Transformers/Sequence Models

Add this configuration:

```python
# PAI Configuration for Transformers
GPA.pc.set_testing_dendrite_capacity(True)  # Debugging flag - start with True
GPA.pc.set_module_names_to_perforate(["Linear"])
GPA.pc.set_output_dimensions([-1, -1, 0])  # [batch, sequence, features]
```

#### For ResNet Models

Add this configuration:

```python
# PAI Configuration for ResNet
GPA.pc.set_testing_dendrite_capacity(True)  # Debugging flag - start with True
GPA.pc.set_module_names_to_perforate(["BasicBlock", "Bottleneck", "Linear"])
GPA.pc.set_module_ids_to_track([".conv1", ".bn1"])
GPA.pc.set_output_dimensions([-1, 0, -1, -1])  # [batch, channels, height, width]
```

#### For Custom/Unknown Models

If the model doesn't match the above patterns, analyze it:

1. **Determine input dimensions:**
   - If images (4D tensors): `[-1, 0, -1, -1]` (batch, channels, height, width)
   - If sequences/text (3D tensors): `[-1, -1, 0]` (batch, sequence, features)

2. **Identify convertible layers:**
   - Look for `nn.Linear`, `nn.Conv2d`, `nn.Conv1d` in their model
   - Start with converting `Linear` layers only for safety
   - Can expand to Conv layers if needed

3. **Add configuration based on analysis:**
```python
# PAI Configuration - analyzed from your model
GPA.pc.set_testing_dendrite_capacity(True)  # Debugging flag - start with True
GPA.pc.set_max_dendrites(5)
GPA.pc.set_module_names_to_perforate(["Linear"])  # Start conservative
GPA.pc.set_output_dimensions([...])  # Based on your tensor shape
# May need to skip certain layers - we'll see from debug output
```

Explain your reasoning for each choice based on what you saw in their model when you make the change.

#### Important: Module ID Naming Convention

🚨 **CRITICAL:** PAI module IDs must be the **exact full path** of the module as it appears in `model.named_modules()`, prefixed with a `.` (dot). Partial suffix names like `.fc1` or `.se.fc2` will **not** match — you must supply the full path like `.stages.2.blocks.0.mlp.fc1`.

**Correct:**
```python
GPA.pc.append_module_ids_to_perforate('.stages.2.blocks.0.mlp.fc1')
GPA.pc.append_module_ids_to_track('.stem.conv1')
```

**Incorrect (will not work):**
```python
GPA.pc.append_module_ids_to_perforate('.mlp.fc1')   # ❌ Suffix only — PAI won't find it
GPA.pc.append_module_ids_to_track('stem.conv1')     # ❌ Missing leading dot
```

**When you want the same layer inside every instance of a repeated block** (e.g., only `conv2` in every ResNet `BasicBlock`, or `mlp.fc1` in every transformer layer), use a block rule instead of listing every id. A block is a module class that has submodules and occurs more than once; the rule names the class and a path relative to it:

```python
GPA.pc.append_block_rules([
    {"block": "BasicBlock", "path": ".conv2", "mode": "perforated"},
    {"block": "BasicBlock", "path": ".conv1", "mode": "tracked"},
])
```

- `block` is the class name, `path` starts with `.` and is relative to the block, and `mode` is `"perforated"` or `"tracked"`.
- The rule applies wherever the path exists, so blocks that lack it are skipped. If it matches nothing, `perforate_model` prints a warning.
- A mode set directly by id (`append_module_ids_to_perforate` / `_track`) beats a block rule, so use an id to carve out an exception such as the last block. A block rule beats a type rule (`append_module_names_to_*`).
- Users can also set block rules in the config CLI: press `e` on a block row.

**When you want to target all layers matching a name pattern** that is not tied to a repeated block, you must create the model first and generate the full paths with a loop:

```python
model = YourModel(...)

for name, mod in model.named_modules():
    if isinstance(mod, torch.nn.Linear):
        if name.endswith('.mlp.fc1'):        # transformer expanding layer
            GPA.pc.append_module_ids_to_perforate('.' + name)
        elif name.endswith('.se.fc2'):       # SE restoring layer
            GPA.pc.append_module_ids_to_perforate('.' + name)

# Track remaining Linear layers without dendrites
GPA.pc.append_module_names_to_track(['Linear'])

model = UPA.perforate_model(model, ...)
```

Note on SE block naming: in squeeze-excitation blocks `fc1` *reduces* (C → C/r) and `fc2` *restores* (C/r → C) — the opposite of transformer MLP convention where `fc1` is the expanding layer.

**→ Next: Proceed to Step 4.**

---

### Step 4: Initialize Model

Find where their model is created. Before adding PAI initialization, **first analyze their validation loop** to determine if they're maximizing or minimizing a metric.

**Look for their validation code to identify:**
- Metrics like `accuracy`, `acc`, `f1`, `precision`, `recall`, `auc` → maximizing
- Metrics like `loss`, `error`, `mse`, `mae`, `rmse`, `cross_entropy` → minimizing
- Check if they're using `max()`, `min()`, or comparing with `best_acc`, `best_loss`, etc.

**Determine maximizing_score:**
- `maximizing_score=True` if tracking accuracy, F1, precision, or any "higher is better" metric
- `maximizing_score=False` if tracking loss, MSE, MAE, error, or any "lower is better" metric

**Then add PAI initialization:**

Find pattern like:
```python
model = YourModel(...)
model = model.to(device)
```

Change it to:
```python
model = YourModel(...)
model = UPA.perforate_model(model, save_name="your_model_dendritic", maximizing_score=True)  # or False
model = model.to(device)
```

**Set maximizing_score based on what you found:**
- If they track `val_acc`, `accuracy`, `val_f1`, etc.: use `maximizing_score=True`
- If they track `val_loss`, `loss`, `val_mse`, `error`, etc.: use `maximizing_score=False`

Tell them: "I analyzed your validation loop and found you're tracking [metric_name]. I've set `maximizing_score=[True/False]` accordingly."

Make this change in their script.

**→ Next: Proceed to Step 5.**

---

### Step 5: Detect and Handle Multi-GPU Setup

🚨 **MANDATORY: Check for DataParallel or DistributedDataParallel BEFORE proceeding to optimizer setup.**

**Analyze their script to check if they're using DataParallel or DistributedDataParallel:**

**Search for these patterns:**
- `torch.nn.DataParallel(model, ...)` or `nn.DataParallel(model, ...)`
- `torch.nn.parallel.DistributedDataParallel(model, ...)` or `DDP(model, ...)`
- Command-line arguments like `--parallel`, `--multi-gpu`, `--distributed`, `--world-size`, `--local_rank`
- Environment checks like `torch.cuda.device_count() > 1`
- Import statements: `from torch.nn.parallel import DistributedDataParallel`
- `torch.distributed.init_process_group` calls

**After searching, report what you found:**

Tell the user: "I searched your script for DataParallel/DDP usage and found: [NONE / DataParallel / DistributedDataParallel]"

**🔍 DECISION POINT - Choose your path based on what you found:**

**❌ NO DataParallel/DDP found:**
- Skip the rest of this step and proceed directly to Step 6 (Setup Optimizer)
- No special multi-GPU handling needed

**✅ DataParallel OR DistributedDataParallel FOUND:**

🚨 **STOP - BLOCKING REQUIREMENT - READ THIS FIRST** 🚨

**Before doing ANYTHING else, you MUST:**

1. **If optional** (command-line argument): Ask "I see your script has an option to use DataParallel/DDP. Are you planning to use it?"
   - Wait for their answer
   - If NO: Skip the rest of this step and proceed to Step 6 (Setup Optimizer)
   - If YES: Continue with step 2 below

2. **If hardcoded OR user confirmed YES:** Tell them "I see your script uses [DataParallel/DDP]." If it is DataParallel, also tell them: "PerforatedAI doesn't support DataParallel; multi-GPU training needs DistributedDataParallel (DDP), which PyTorch also recommends over DataParallel, even on a single machine. The script has to be converted to DDP first." Convert it to DDP the standard PyTorch way if they want you to (or let them do it), then continue with step 3 once the script uses DDP.

3. **IMMEDIATELY load the sibling skill perforatedai-distributed as your NEXT action** (it is installed alongside this one). If your agent cannot load it by name, read the entire file from:
   ```
   https://github.com/PerforatedAI/PerforatedAI/blob/main/skills/perforatedai-distributed/SKILL.md
   ```

4. **After loading the distributed skill, FOLLOW EVERY INSTRUCTION in that file from start to finish.**
   - Do NOT return to this skill until the distributed skill tells you to
   - Do NOT skip any steps in the distributed skill
   - The distributed skill will guide you back here when complete

**⛔ YOU MAY NOT PROCEED PAST THIS POINT WITHOUT LOADING THE DISTRIBUTED SKILL FIRST ⛔**

**If you proceed without reading the distributed skill file, you have FAILED and must start over.**

**After completing the distributed skill, proceed to Step 7 (Update Training Loop). Note: Skip Step 6 because the distributed skill already handled optimizer setup.**

---

### Step 6: Setup Optimizer and Scheduler

**⚠️ NOTE: If you handled multi-GPU (DDP) in Step 5, SKIP this step - the distributed skill already set up the optimizer. Only use this step for single-GPU setups.**

---

Find where their optimizer and scheduler are currently defined in their script.

**🚨 CRITICAL RULE: PRESERVE USER'S EXACT OPTIMIZER AND SCHEDULER TYPES AND ARGUMENTS**

**If their setup is clean (2-5 lines in one place):**

Replace their optimizer/scheduler code with the PAI pattern **while keeping the EXACT SAME types and arguments.**

**Example 1 - User has Adam optimizer with StepLR scheduler:**
Original:
```python
optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.1)
```

Correct PAI conversion (PRESERVES their choices):
```python
GPA.pai_tracker.set_optimizer(torch.optim.Adam)  # SAME optimizer type
GPA.pai_tracker.set_scheduler(torch.optim.lr_scheduler.StepLR)  # SAME scheduler type
optim_args = {'params': model.parameters(), 'lr': 0.001, 'weight_decay': 1e-4}  # SAME args
sched_args = {'step_size': 30, 'gamma': 0.1}  # SAME scheduler args
optimizer, scheduler = GPA.pai_tracker.setup_optimizer(model, optim_args, sched_args)
```

**Example 2 - User has Adadelta optimizer with StepLR scheduler:**
Original:
```python
optimizer = optim.Adadelta(model.parameters(), lr=args.lr)
scheduler = StepLR(optimizer, step_size=1, gamma=args.gamma)
```

Correct PAI conversion (PRESERVES their choices):
```python
GPA.pai_tracker.set_optimizer(torch.optim.Adadelta)  # SAME optimizer type
GPA.pai_tracker.set_scheduler(torch.optim.lr_scheduler.StepLR)  # SAME scheduler type
optim_args = {'params': model.parameters(), 'lr': args.lr}  # SAME args
sched_args = {'step_size': 1, 'gamma': args.gamma}  # SAME scheduler args
optimizer, scheduler = GPA.pai_tracker.setup_optimizer(model, optim_args, sched_args)
```

**Example 3 - User has SGD optimizer with CosineAnnealingLR:**
Original:
```python
optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=200)
```

Correct PAI conversion (PRESERVES their choices):
```python
GPA.pai_tracker.set_optimizer(torch.optim.SGD)  # SAME optimizer type
GPA.pai_tracker.set_scheduler(torch.optim.lr_scheduler.CosineAnnealingLR)  # SAME scheduler type
optim_args = {'params': model.parameters(), 'lr': 0.1, 'momentum': 0.9, 'weight_decay': 5e-4}  # SAME args
sched_args = {'T_max': 200}  # SAME scheduler args
optimizer, scheduler = GPA.pai_tracker.setup_optimizer(model, optim_args, sched_args)
```

**MANDATORY RULES:**
1. **DO NOT** change the optimizer type (keep Adam/SGD/AdamW/Adadelta/etc. exactly as user had)
2. **DO NOT** change the scheduler type (keep StepLR/CosineAnnealingLR/ExponentialLR/etc. exactly as user had)
3. **DO NOT** change optimizer arguments (preserve lr, weight_decay, momentum, betas, etc.)
4. **DO NOT** change scheduler arguments (preserve step_size, gamma, T_max, patience, etc.)
5. **DO** remove any `scheduler.step()` calls in their training loop - PAI handles this automatically **ONLY IF** you are initializing the scheduler within setup_optimizer by passing sched_args AND returning a scheduler from the function. If NOT using setup_optimizer with sched_args, user must manage scheduler.step() themselves.
6. If user has NO scheduler, use `set_scheduler(None)` or omit the set_scheduler call

**If their setup is complex (scattered across functions, custom classes, framework-managed, etc.):**

Don't try to replace it. Instead, add this single line after their optimizer is fully created:

```python
# Their existing optimizer/scheduler setup stays unchanged
optimizer = ...  # Their code
scheduler = ...  # Their code (if they have one)

# Add only this line after optimizer creation
GPA.pai_tracker.set_optimizer_instance(optimizer)
```

Tell them: "Your optimizer setup is complex, so I'm using the simpler integration method. PAI will work with your existing optimizer configuration."

**IMPORTANT NOTE:** When using `set_optimizer_instance`, PAI will NOT handle the scheduler. You must keep all existing `scheduler.step()` calls in your training loop.

**🔍 CHECK: Does their code use multiple optimizers?**

Before calling `set_optimizer_instance`, scan their code for multiple optimizer definitions (e.g., separate optimizers for encoder/decoder, backbone/head, generator/discriminator, etc.).

**If they have multiple optimizers:**

`set_optimizer_instance` accepts an `additional_optimizers` list for this case:

```python
GPA.pai_tracker.set_optimizer_instance(main_optimizer, additional_optimizers=[optimizer2, optimizer3])
```

- The **first argument** (`main_optimizer`) must be the optimizer that contains the **perforated modules** (the ones listed in `set_module_names_to_perforate`). PAI will add dendrite parameters to this optimizer's param groups.
- **`additional_optimizers`** should contain all other optimizers in the training setup. PAI will handle freezing/unfreezing their parameters correctly across n/p mode switches, but will NOT add dendrites to them.

**🚨 IMPORTANT LIMITATION:** PAI currently only supports perforating modules that are covered by a single optimizer — the first argument to `set_optimizer_instance`. Modules whose parameters are split across multiple optimizers cannot be perforated. Design your `set_module_names_to_perforate` configuration accordingly so all perforated modules live in the main optimizer.

**🏆 BEST PRACTICE: Extract optimizer/scheduler setup into a helper function**

Whether using `setup_optimizer` or `set_optimizer_instance`, the optimizer and scheduler must be rebuilt identically after each `restructured=True` event. The safest way to guarantee this is to extract the setup into a shared function called from both the initial setup and the restructured block:

```python
def build_optimizer_and_scheduler(model, args):
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=args.momentum)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.1)
    return optimizer, scheduler

# Initial setup
optimizer, scheduler = build_optimizer_and_scheduler(model, args)
GPA.pai_tracker.set_optimizer_instance(optimizer)

# After restructure
elif restructured and not training_complete:
    optimizer, scheduler = build_optimizer_and_scheduler(model, args)
    GPA.pai_tracker.set_optimizer_instance(optimizer)
```

This prevents subtle divergence where the initial setup and restructured setup drift apart over time. Always recommend this pattern for any setup more complex than 2-3 lines.

---

### Step 7: Update Training Loop

Find their validation step in the training loop. You need to update it to use PAI's `add_validation_score` function.

**Multi-GPU:** If you set up DDP in Step 5, use the `add_validation_score` block from the perforatedai-distributed skill instead of the patterns below (it re-wraps the model after a restructure), then continue with the training-loop changes further down this step.

**Pattern 1 - If they used PAI optimizer setup (Step 6, first option):**

Find where validation completes and they have a validation score. Add the PAI score tracking and restructuring logic.

Look for something like:
```python
val_acc = validate(model, val_loader)
# or
val_loss = compute_loss(model, val_loader)
```

After this, add:
```python
# Add PAI score tracking
model, restructured, training_complete = GPA.pai_tracker.add_validation_score(val_acc, model)  # Pass actual value (val_acc or val_loss)
model = model.to(device)  # Re-apply device settings

if training_complete:
    print("PAI training complete!")
    break

elif restructured and not training_complete:
    # Model was restructured (dendrites added/incorporated)
    # A DDP-wrapped model comes back unwrapped here: re-wrap it before
    # rebuilding the optimizer (see the perforatedai-distributed skill)
    # Reinitialize optimizer with EXACT SAME settings from Step 6
    # Example: if Step 6 used Adadelta with StepLR:
    optim_args = {'params': model.parameters(), 'lr': args.lr}  # EXACT SAME as Step 6
    sched_args = {'step_size': 1, 'gamma': args.gamma}  # EXACT SAME as Step 6
    optimizer, scheduler = GPA.pai_tracker.setup_optimizer(model, optim_args, sched_args)
```

**🚨 CRITICAL:** 
- Use the EXACT SAME optim_args and sched_args from Step 6
- If Step 6 used StepLR, use StepLR args here (step_size, gamma)
- If Step 6 used CosineAnnealingLR, use those args here (T_max, etc.)
- DO NOT change optimizer/scheduler types or arguments in the restructured block
- Just pass the actual validation value (val_acc or val_loss). PAI handles maximization/minimization internally.

**Pattern 2 - If they used `set_optimizer_instance` (Step 6, second option):**

Find where validation completes. Add the PAI score tracking and restructuring logic.

**NOTE:** When using `set_optimizer_instance`, PAI does NOT handle the scheduler. Keep all existing `scheduler.step()` calls in your training loop.

After validation, add:
```python
# Add PAI score tracking
model, restructured, training_complete = GPA.pai_tracker.add_validation_score(val_score, model)  # Pass actual value
model = model.to(device)  # Re-apply device settings

if training_complete:
    print("PAI training complete!")
    break

elif restructured and not training_complete:
    # Model was restructured - reinitialize optimizer exactly as they had it
    # (a DDP-wrapped model comes back unwrapped here: re-wrap it first)
    # Copy their ENTIRE original optimizer setup (including any complex initialization)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)  # Their exact setup
    # If they had scheduler, recreate it too
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=30)  # If they had one
    # Then tell PAI about it
    GPA.pai_tracker.set_optimizer_instance(optimizer)
```

When `restructured=True`, recreate the optimizer exactly as it was originally defined - if their setup was complex with function calls or multiple steps, copy all of that.

**IMPORTANT: Modify their training loop to handle dynamic completion**

PAI automatically decides when training is complete (when dendrites stop improving validation score). Because of this, their training loop needs to be able to run indefinitely or for many epochs.

**Find their training loop:**
```python
for epoch in range(1, args.epochs + 1):
    # training code
```

**🚨 CRITICAL: Change it to this EXACT pattern (DO NOT use epoch = 0):**

```python
epoch = -1  # 🚨 MUST BE -1, NOT 0! (will increment to 0 at loop start)
while True:
    epoch += 1
    # training code
    # ... validation ...
    # PAI's training_complete will break the loop
```

**Why epoch = -1 and not 0:**
- The loop immediately increments `epoch += 1` BEFORE any training code
- Starting at -1 means the first epoch will be 0 (or 1 if they increment before use)
- This matches their original loop behavior where `range(1, args.epochs + 1)` starts at 1
- **NEVER use `epoch = 0` - this would make the first epoch 1, breaking compatibility**

Tell them: "I've modified your training loop to allow PAI to control when training ends via the `training_complete` flag. PAI will automatically break the loop when adding more dendrites no longer improves validation score."

**⚠️ WARNING:** If their code has epoch-dependent behavior (learning rate schedules, early stopping, etc.), make sure those still work correctly with the modified loop structure.

**After making all the code changes:** Tell them:
> "I've integrated PerforatedAI into your training script. Note: I set `set_testing_dendrite_capacity(True)` which is a debugging flag that helps verify dendrites are being added correctly. We'll change this to `False` for full training after confirming everything works."

### Step 8: Configuration Tuning

⛔ **This step is required — do not skip it. Do NOT proceed to Step 9 until you have asked every sub-question below and received an answer from the user. Auto mode does NOT apply here.**

#### 7.0 Switch Mode

By default PAI uses history-based switching — it adds a dendrite when validation score stops improving. Ask if they want predictable/fixed-interval switching instead:

Ask: "Would you like to use non-default fixed-switch-mode, where PAI switches between main and dendrite training on a fixed epoch schedule rather than waiting for plateau detection? This makes total training time more predictable and shorter but often results in lower scores."

**→ STOP. Wait for the user's answer before reading further.**

If yes, add these lines to the PAI configuration block (before `perforate_model`):

```python
GPA.pc.set_switch_mode(GPA.pc.DOING_FIXED_SWITCH)
GPA.pc.set_n_fixed_switch_num(30)     # epochs between each subsequent switch (neuron mode)
GPA.pc.set_first_fixed_switch_num(30) # epochs before the very first switch
```

- `set_switch_mode(GPA.pc.DOING_FIXED_SWITCH)` — enable fixed-interval switching mode
- `set_n_fixed_switch_num` — how many epochs between each switch after the first (neuron mode)
- `set_first_fixed_switch_num` — how many epochs to train before the first switch (can differ from subsequent switches if a longer warmup is desired)

Set both to the same value for uniform switching throughout training.

#### 7.1 Additional Score Tracking (Training and Test)

**Understanding the three dataset types:**
- **Training set**: Used for training the model (every epoch)
- **Validation set**: Used to track performance and make dendrite decisions (every epoch) - this is the MAIN metric
- **Test set**: Typically evaluated ONLY at the end for final results (optional)

**🚨 CRITICAL: The validation metric is ALREADY tracked by PAI via `add_validation_score()`. DO NOT duplicate it.**

**First, check if they have a test set:**

Look for a `test_loader`, `test_dataset`, or separate test evaluation function in their code. 

**If they have a test set:**

Ask: "I see you have a test set that's normally evaluated at the end. Would you like me to add:
1. Training score tracking every epoch (helps detect overfitting)
2. Test score tracking every epoch (lets you see test scores for EVERY architecture/dendrite count in `_best_arch_scores.csv`, not just your final architecture)"

**→ STOP. Wait for the user's answer before reading further.**

**If they DON'T have a test set (only train/val):**

Ask: "Would you like me to add training score tracking every epoch? This helps me make better optimization recommendations by comparing training vs validation trends (e.g., detecting overfitting)."

**→ STOP. Wait for the user's answer before reading further.**

**If yes, modify their training loop:**

**Pattern with all three datasets (train, validation, test):**

```python
# Each epoch
train_acc = train(model, train_loader)
val_acc = validate(model, val_loader)
test_acc = test(model, test_loader)  # Usually only done at end, but can track every epoch

# Track extra scores (training and test)
GPA.pai_tracker.add_extra_score(train_acc, "train")
GPA.pai_tracker.add_extra_score(test_acc, "test")

# Main validation metric for dendrite decisions (NOT duplicated in add_extra_score)
model, restructured, training_complete = GPA.pai_tracker.add_validation_score(val_acc, model)
```

**Pattern with only two datasets (train, validation):**

```python
# Each epoch
train_acc = train(model, train_loader)
val_acc = validate(model, val_loader)

# Track training score only
GPA.pai_tracker.add_extra_score(train_acc, "train")

# Main validation metric for dendrite decisions
model, restructured, training_complete = GPA.pai_tracker.add_validation_score(val_acc, model)
```

**Implementation: For training scores** - Track during the training loop (don't run a separate evaluate):
```python
# Inside the training loop, accumulate metrics
train_loss_total = 0
train_correct = 0
train_total = 0

for batch in train_loader:
    optimizer.zero_grad()
    outputs = model(inputs)
    loss = criterion(outputs, targets)
    loss.backward()
    optimizer.step()
    
    # Accumulate stats during training
    train_loss_total += loss.item()
    train_correct += (outputs.argmax(1) == targets).sum().item()  # For classification
    train_total += targets.size(0)

# After training epoch, calculate training score
train_acc = train_correct / train_total  # Or use train_loss_total / len(train_loader) for loss
GPA.pai_tracker.add_extra_score(train_acc, "train")
```

**Implementation: For test scores** - Use their existing test/evaluate function:
```python
# After validation, evaluate on test set (if they have one)
test_acc = test(model, test_loader)  # Or evaluate(model, test_loader)
GPA.pai_tracker.add_extra_score(test_acc, "test")
```

**Advanced: If they track MULTIPLE metrics on the same dataset:**

For example, top-1 and top-5 accuracy:
```python
val_acc1 = evaluate_top1(model, val_loader)
val_acc5 = evaluate_top5(model, val_loader)

# Main metric for dendrite decisions
model, restructured, training_complete = GPA.pai_tracker.add_validation_score(val_acc1, model)

# Secondary metric for analysis only
GPA.pai_tracker.add_extra_score(val_acc5, "validation_top5")
```

Make these changes in their script.


**After optional configurations:**

Tell them: "Configuration complete! Now let's verify the integration works."

### Step 9: Verify Dendrite Integration

Run the training script yourself in the background and stream output until the success message appears or an error occurs:

```bash
<python> <training_script> 2>&1 | tee /tmp/pai_train.log
```

**Look for this success message from tracker_perforatedai:**
```
Successfully added 3 dendrites with GPA.pc.set_testing_dendrite_capacity(True) (default).
You may now set that to False and run a real experiment.
```

This message will appear automatically after 7 epochs if everything is working correctly. If the script errors before that, diagnose and fix the issue, then re-run.

**Once they see this success message:**

Say: "Great! The test completed successfully. I'll now switch to full training mode."

Find the line:
```python
GPA.pc.set_testing_dendrite_capacity(True)  # Debugging flag - start with True
```

Change it to:
```python
GPA.pc.set_testing_dendrite_capacity(False)  # Full training mode
```

Make this change in their script and tell them: "Full training can now be run. PAI will add dendrites dynamically and manage the training process."

**If the success message does NOT appear:**

This means errors occurred during the test. Tell the user: "The test didn't complete successfully. Let's debug the issue."

Switch to debugging mode:
- Review the error messages from the terminal output
- Review the configuration (dimensions, module names, input shapes)
- Reference the [Debugging](#debugging-common-issues) section below for common issues
- Check the debugging documentation in [api/debugging.md](https://github.com/PerforatedAI/PerforatedAI/blob/main/api/debugging.md)

### Follow-up Support

After the initial setup and verification, full training can now be run.  Ask the user if they would like to run it or have you kick it off.

**When training is complete:**
- Say **"Analyze my perforated results"** to review outputs and get optimization recommendations (uses perforatedai-analyze skill)
- Say **"Debug my perforated model"** if you encounter issues during training

---

### 2. "Debug my perforated model" - Debug and Optimize

When the user says **"Debug my perforated model"**, help them debug or optimize an existing PerforatedAI integration.

---

**Step 1: Get their training script and the issue**

Ask: "What's the path to your training script, and what issue are you experiencing? If you're getting a crash or error, please copy-paste the full error message/traceback."

**→ STOP. Wait for the user's answer before reading further.**

**Wait for their response.**

Read the script and analyze the current PAI setup.

**Step 2: Check integration completeness**

Verify all required components are present:
- ✅ Imports (GPA, UPA)
- ✅ Configuration (set_testing_dendrite_capacity, set_max_dendrites, etc.)
- ✅ Model initialization (UPA.perforate_model)
- ✅ Optimizer setup (setup_optimizer or set_optimizer_instance)
- ✅ Training loop (add_validation_score)

Report any missing components and offer to add them.

**Step 3: Enable debug mode if needed**

Check if `set_testing_dendrite_capacity` is currently set to `False` in their script.

**If set to False:**
- Ask: "I see you have `set_testing_dendrite_capacity(False)`. Does the crash/issue still occur when you set it to `True`?"

**→ STOP. Wait for the user's answer before reading further.**

**Based on their answer:**
- **If they say "yes" or "not sure":** Change it to `True` in their script and tell them:
  > "I've temporarily set `testing_dendrite_capacity=True` for debugging. This runs a simplified 7-epoch test which helps isolate issues. We'll set it back to `False` after fixing the problem."
  
- **If they say "no, it works fine with True":** Tell them:
  > "The issue only occurs with `testing_dendrite_capacity=False`. This suggests the problem is related to full training mode. Let's debug with it set to `False` to reproduce the actual issue."
  > Keep it set to `False` for debugging.

**If already set to True:**
- Proceed with debugging - no changes needed

**Step 4: Analyze the issue**

**If the user hasn't provided the error/issue yet**, ask: "What specific issue are you experiencing? If you're getting a crash or error, please copy-paste the full error message/traceback."

**→ STOP. Wait for the user's answer before reading further.**

Once you have the error/issue description, analyze it:

Common scenarios:

**A. "Training errors / crashes"**
- Once you have the error traceback, analyze it for common issues:
  - Dimension mismatches in `set_output_dimensions()`
  - Wrong module names in `set_module_names_to_perforate()`
  - Device placement issues (model not on correct device after restructuring)
  - Optimizer not reinitialized after restructuring
- Check [api/debugging.md](https://github.com/PerforatedAI/PerforatedAI/blob/main/api/debugging.md) for detailed debugging steps

**B. "Dendrites not being added"**
- Verify based on n_epochs_to_switch, improvement_threshold, and save_name_scores.csv that enough epochs have passed such that dendrites should have been added
- Check improvement_threshold - may be too strict
- Check epoch count that enough epochs have passed
- Verify validation scores are being passed to `add_validation_score()`

**C. "Dendrites added but performance worse"**
- Check if `maximizing_score` matches their metric (True for accuracy, False for loss)
- Verify they're passing the raw score value (not negated)

**Step 5: Make fixes**

Based on the identified issue, make the necessary code changes directly in their script.

**Step 6: Verification and restore settings**

After fixes, tell them what was changed and **ask them to run the training script**.

Say: "Please run your training script now and let me know:
- Does it run without errors?
- What output do you see?"

**Do not run the script yourself - wait for the user to run it and report back.**

**If you changed `testing_dendrite_capacity` to True in Step 3:**
- Tell them: "First, run a quick test with `testing_dendrite_capacity=True` to verify the fix works in debug mode."
- After they confirm it works, change it back to `False` and tell them:
  > "Great! I've set `testing_dendrite_capacity=False` back for full training. Run your training again to confirm everything works in production mode."

**If it was already True or you kept it False:**
- Just tell them what to look for when they run training with current settings

---

### 3. "Analyze my perforated results" - Review Training Outputs

**This functionality has been moved to a separate skill.**

When the user says **"Analyze my perforated results"**, they should use the **perforatedai-analyze** skill which provides:
- Comprehensive analysis of training CSV outputs
- Performance insights and dendrite impact assessment
- Optimization recommendations based on results
- Learning rate and scheduler tuning suggestions
- Module selection optimization

Tell them: "For analyzing your training results, please use the perforatedai-analyze skill. Just say 'Analyze my perforated results' and the analysis skill will be loaded automatically."

---

### 4. "Load my perforated model for inference" - Deploy Trained Models

When the user wants to load a trained perforated model for **inference** or **deployment** (not continued training), use this workflow.

**Important: This is for loading models WITHOUT the PAI tracker for inference/deployment. For resuming training or transfer learning, see [api/customization.md Section 7](https://github.com/PerforatedAI/PerforatedAI/blob/main/api/customization.md#7-loading).**

---

**Step 1: Confirm the use case**

Ask: "Are you loading this model for:
1. **Inference/deployment** (make predictions, no training)
2. **Fine-tuning** (standard PyTorch training with frozen dendrites)
3. **Continued dendrite training** (resume PAI training with more dendrite additions)
4. **Transfer learning** (retrain for new task with dendrite additions)
5. **Start dendrite training from a fine-tuned non-PAI model** (skip the n phase and add dendrites immediately)

Options 3 and 4 require different loading functions - see [api/customization.md Section 7](https://github.com/PerforatedAI/PerforatedAI/blob/main/api/customization.md#7-loading)."

**→ STOP. Wait for the user's answer before reading further.**

**If they choose option 1 or 2** (inference or fine-tuning without dendrite additions), proceed with steps below.

**If they choose option 3 or 4**, tell them:
> "For continued dendrite training or transfer learning, you need `UPA.load_system()` or `UPA.load_pretrained_model()` instead. See the Loading section in [api/customization.md](https://github.com/PerforatedAI/PerforatedAI/blob/main/api/customization.md#7-loading) for details. I can help you implement that if needed."

**If they choose option 5** (start dendrite training from a fine-tuned non-PAI model, skipping the n phase):

The standard PAI flow starts in n mode and waits for the score to plateau before adding dendrites. If the model is already fine-tuned, that n phase is unnecessary — dendrites can be added immediately. Two helper functions exist for this:

- **`UPA.initialize_dendrites(model, sample_input, num_dendrites=1)`** — adds `num_dendrites` full dendrite candidates to every perforated module and returns to n mode (complete n→p→n cycles). Use this when you want dendrites already present but want to train in n mode first.
- **`UPA.start_p_mode(model, sample_input)`** — adds one dendrite candidate and immediately starts in p mode (one n→p cycle, no n→p→n). Use this when you want to skip the n phase entirely and begin dendrite training right away. `num_dendrites_added` stays at 0 since no dendrite has been committed yet.

Both functions require one forward+backward pass to initialize dendrite array sizes — pass a single sample batch as `sample_input`. Call them **after** loading your fine-tuned weights and calling `UPA.perforate_model()`, and **before** creating the optimizer.

```python
# Load your fine-tuned weights first, then perforate, then initialize dendrites:
model = load_your_pretrained_weights(model)
model = UPA.perforate_model(model, ...)

# Option A: add 1 dendrite and stay in n mode
model = UPA.initialize_dendrites(model, sample_batch)

# Option B: add 1 dendrite candidate and immediately start in p mode
model = UPA.start_p_mode(model, sample_batch)

# Then create optimizer as normal
optimizer, lr_scheduler = create_optimizer_and_scheduler(model, args, ...)
```

For simple GD dendrites (using only the `perforatedai` library): use `initialize_dendrites` with `num_dendrites=1` (2 cycles, ends in n mode).
For Perforated Backpropagation dendrites (using the `perforatedbp` library): use `start_p_mode` (1 cycle, ends in p mode) since PB training begins immediately in p.

---

**Step 2: Verify _pai checkpoint exists**

**First, check if they enabled _pai saves during training:**

Ask: "During training, did you set `GPA.pc.set_pai_saves(True)` in your configuration?"

**→ STOP. Wait for the user's answer before reading further.**

**If YES or they're not sure:**
- Tell them: "If you set `set_pai_saves(True)`, PAI automatically created optimized `_pai` checkpoints. Let me check for them."
- Ask: "What was your `save_name` during training? (default is 'PAI')"
- **→ STOP. Wait for the user's answer before reading further.**
- Check if files like `{save_name}/best_model_pai.pt` or `{save_name}/latest_pai.pt` exist

**If they have _pai checkpoints:**
- Proceed to Step 3 with `load_pai_model()`

**If NO _pai checkpoints found:**
- Tell them: "I don't see any `_pai` checkpoints. You can still load regular checkpoints, but they include training scaffolding which increases memory usage. For production deployment, I recommend re-running a short training session with `GPA.pc.set_pai_saves(True)` to generate optimized checkpoints."
- Ask: "Would you like to:
  1. Load the regular checkpoint anyway (works but less efficient)
  2. Re-run training briefly with `set_pai_saves(True)` to generate optimized checkpoints"

**→ STOP. Wait for the user's answer before reading further.**

**If they choose option 1**, proceed to Step 3 but note the limitation in your explanation.

---

**Step 3: Create inference script**

Create a new Python script (or ask where they want the code added) with the following pattern:

```python
from perforatedai import network_perforatedai as NPA
import torch

# Step 1: Create the base model architecture (same as during training)
model = YourModelClass()  # Use same architecture as training

# Step 2: Load the _pai checkpoint
# This automatically:
# - Calls convert_network() to wrap modules
# - Reconstructs dendrite structure
# - Loads all weights (neurons + dendrites)
model = NPA.load_pai_model(model, 'PAI/best_model_pai.pt')

# Step 3: Set to eval mode and move to device
model.eval()
model = model.to('cuda')  # or 'cpu'

# Step 4: Run inference
with torch.no_grad():
    output = model(input_data)
    # Process output as needed
```

**Key points to explain:**

1. **No PAI tracker needed**: `load_pai_model()` handles everything - no `perforate_model()`, no `GPA.pc` configuration, no tracker initialization
2. **Model architecture must match**: They need to instantiate the same base model class used during training
3. **Dendrites are frozen**: The loaded model has dendrites integrated but frozen - perfect for inference
4. **No training scaffolding**: `_pai` checkpoints have minimal memory footprint

---

**Step 4: Fine-tuning (optional)**

If they chose fine-tuning in Step 1, add this after loading:

```python
# Load the model (same as above)
model = NPA.load_pai_model(model, 'PAI/best_model_pai.pt')
model = model.to('cuda')

# Standard PyTorch fine-tuning (dendrites stay frozen)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

for epoch in range(num_epochs):
    model.train()
    for batch in train_loader:
        optimizer.zero_grad()
        output = model(batch)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
    
    # Save fine-tuned model
    torch.save(model.state_dict(), 'finetuned_model.pt')
```

Explain: "This fine-tunes the entire model (neurons + frozen dendrites) using standard PyTorch. The dendrite structure remains fixed - no new dendrites are added."

---

**Step 5: Sharing/Deployment**

If they're deploying or sharing the model, provide additional guidance:

**For sharing with others:**
```python
# Recipients need perforatedai installed but NOT perforatedbp
# pip install perforatedai

# Then they can load with the same code:
model = YourModelClass()
model = NPA.load_pai_model(model, 'best_model_pai.pt')
```

**For production deployment:**
- `_pai` models are self-contained - just ship the `.pt` file and model architecture definition
- No PAI tracker or configuration needed
- Dendrites are baked into the model structure

---

**Common questions:**

**Q: Can I convert a regular checkpoint to _pai format?**
A: No, you need to enable `GPA.pc.set_pai_saves(True)` during training. If you only have regular checkpoints, you can:
1. Load with `UPA.load_system()` (requires full PAI setup)
2. Run a few training epochs with `set_pai_saves(True)` to generate `_pai` versions

**Q: What's the difference between `load_pai_model()` and `load_system()`?**
A: 
- `load_pai_model()`: Inference/deployment, no tracker, dendrites frozen, minimal memory
- `load_system()`: Resume training, requires tracker, can add more dendrites, keeps all training state

**Q: Can I add more dendrites after loading with `load_pai_model()`?**
A: No. For continued dendrite training, use `UPA.load_system()` or `UPA.load_pretrained_model()` instead. See [api/customization.md Section 7](https://github.com/PerforatedAI/PerforatedAI/blob/main/api/customization.md#7-loading).

**Q: When should I use `UPA.load_net()` instead of `UPA.load_system()`?**
A: Use `load_net` any time you are loading a perforated checkpoint under a **new save name** or starting a fresh training run from existing weights. `load_system` restores the full tracker state including `current_best_validation_score` from the previous run. If that saved score is high and future training scores never exceed it, `best_model.pt` will never be written to the new save folder — and the tracker will crash with a `FileNotFoundError` when it tries to copy `best_model.pt` before a switch.

**Rule of thumb:**
- Same save name, continuing where you left off → `load_system`
- New save name, initializing weights only (transfer, fine-tune, initialize dendrites) → `load_net`

`load_net` loads only the model weights; the tracker starts fresh with `current_best_validation_score = 0` so `best_model.pt` will be created normally on the first improved score.

---

### 5. "Export my perforated model" - ONNX/TFLite/TorchScript Export

When the user wants to export a trained perforated model to **ONNX**, **TFLite**, or **TorchScript** for deployment on non-PyTorch platforms (mobile, edge devices, web, C++ runtimes), use this workflow.

**Important: This is for exporting models to platform-agnostic formats AFTER training completes. For PyTorch inference, see entry point #4 ("Load my perforated model for inference").**

---

**Step 1: Confirm the export target**

Ask: "What format do you need to export to?
1. **ONNX** (most platforms, TensorRT, ONNX Runtime)
2. **TFLite** (Android, iOS, embedded systems via TensorFlow Lite)
3. **TorchScript** (C++ production, PyTorch Serve)
4. **Other** (specify your target platform)"

**→ STOP. Wait for the user's answer before reading further.**

**Common use cases:**
- **ONNX**: Cross-platform inference, GPU acceleration with TensorRT, ONNX Runtime deployment
- **TFLite**: Mobile apps (Android/iOS), microcontrollers, edge TPUs
- **TorchScript**: Production C++ environments, PyTorch Serve, when you need full PyTorch compatibility

---

**Step 2: Apply PAI cleanup (REQUIRED for all export formats)**

**CRITICAL: You must apply these two PAI transformations BEFORE exporting. They convert PAI's dendritic wrapper structure into standard PyTorch operations.**

```python
from perforatedai import blockwise_perforatedai as BPA
from perforatedai import clean_perforatedai as CPA

# Set to eval mode (standard PyTorch requirement)
model.eval()

# Apply PAI cleanup - THE ONLY PAI-SPECIFIC REQUIREMENT
model = BPA.blockwise_network(model)
model = CPA.refresh_net(model)
```

**What these do:**
- `BPA.blockwise_network()`: Converts dendritic computation into standard PyTorch Conv/Linear blocks
- `CPA.refresh_net()`: Removes PAI wrapper classes (`PAINeuronModule`, `PAIDendriteModule`), leaving pure PyTorch modules

**Why this is required:**
- PAI wrapper classes are training scaffolding that ONNX/TFLite/TorchScript exporters don't understand
- After cleanup, dendrites become standard Conv/Mul/Add operations that trace cleanly
- Cleanup is one-way: you can't resume PAI training after this (save a checkpoint before cleanup if needed)

**Optional (not PAI-specific):**
- `model.cpu()` - Moves to CPU before export (common practice, but can export on GPU)
- Output suppression - BPA/CPA print some info; suppress with `contextlib.redirect_stdout()` if desired

---

**Step 3: Export to ONNX**

After applying BPA + CPA cleanup:

```python
import torch

# Prepare dummy input matching your model's input shape
# Example: for (batch, channels, height, width)
dummy_input = torch.randn(1, 3, 224, 224)  # Adjust shape to match your model

onnx_path = 'model.onnx'

# Standard ONNX export
torch.onnx.export(
    model,
    dummy_input,
    onnx_path,
    export_params=True,
    opset_version=11,  # 10+ works; higher versions have more operators
    do_constant_folding=True,  # Optimize constants at export time
    input_names=['input'],
    output_names=['output'],
    dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}},  # Optional: allow variable batch size
    dynamo=False  # Optional: use legacy exporter for better compatibility
)

print(f"Exported to {onnx_path}")
```

**Key export parameters explained:**
- `opset_version=11`: Use 10+ for modern operators; higher is fine, not PAI-specific
- `do_constant_folding=True`: Bakes constants at export time, reduces runtime computation
- `dynamic_axes`: Optional - allows variable batch size; omit for fixed batch (sometimes faster)
- `dynamo=False`: Optional - uses legacy `torch.onnx.export`; omit or set to `True` for newer `torch.export` path

**Verify the export:**
```python
import onnxruntime as ort

# Load and test the ONNX model
ort_session = ort.InferenceSession(onnx_path)
test_input = dummy_input.numpy()
ort_outputs = ort_session.run(None, {ort_session.get_inputs()[0].name: test_input})
print(f"ONNX output shape: {ort_outputs[0].shape}")
```

---

**Step 4: Convert ONNX to TFLite (optional, for mobile/edge)**

If the user needs TFLite (for Android, iOS, microcontrollers):

**Install conversion tools:**
```bash
pip install onnx onnxsim onnx2tf tensorflow
```

**Convert:**
```python
import subprocess
import sys
import onnx
import onnxsim

# Step 1: Simplify ONNX (RECOMMENDED for TFLite, not PAI-specific)
# This is a workaround for onnx2tf/TFLite issues with quantization.
# It folds standalone Constant ops into consuming ops, preventing
# INT8 quantization failures. Skip this if you only need float32 TFLite.
onnx_model = onnx.load(onnx_path)
simplified_model, check = onnxsim.simplify(onnx_model)
simplified_path = 'model_simplified.onnx'
onnx.save(simplified_model, simplified_path)
print("✓ Simplified ONNX model")

# Step 2: Convert to TensorFlow SavedModel
saved_model_dir = 'saved_model'
result = subprocess.run(
    [sys.executable, "-m", "onnx2tf", "-i", simplified_path, "-o", saved_model_dir, "-osd"],
    capture_output=True, text=True, timeout=120
)
if result.returncode != 0:
    print(f"onnx2tf error: {result.stderr}")
    raise Exception("onnx2tf conversion failed")
print(f"✓ Converted to TF SavedModel at {saved_model_dir}")

# Step 3: Convert to TFLite
import tensorflow as tf

# Float32 TFLite (no quantization)
converter = tf.lite.TFLiteConverter.from_saved_model(saved_model_dir)
tflite_model = converter.convert()
with open('model.tflite', 'wb') as f:
    f.write(tflite_model)
print("✓ Created float32 TFLite model")

# Optional: INT8 quantization (smaller, faster, slight accuracy loss)
# Requires representative dataset for calibration
def representative_dataset():
    # Provide 100-500 samples from your training data
    for i in range(100):
        sample = ...  # Get a sample from your dataset
        yield [sample.astype(np.float32)]

converter_quant = tf.lite.TFLiteConverter.from_saved_model(saved_model_dir)
converter_quant.optimizations = [tf.lite.Optimize.DEFAULT]
converter_quant.representative_dataset = representative_dataset
tflite_quant_model = converter_quant.convert()
with open('model_int8.tflite', 'wb') as f:
    f.write(tflite_quant_model)
print("✓ Created INT8 quantized TFLite model")
```

**TFLite conversion notes:**
- **onnxsim is optional** (only needed to fix INT8 quantization issues with onnx2tf - NOT a PAI requirement)
- Float32 TFLite: ~same size as ONNX, full accuracy, no simplification needed
- INT8 quantized: ~4× smaller, faster on mobile/edge, slight accuracy drop (<1% typical)
- For INT8, provide representative samples from your actual data distribution
- These are **TFLite/onnx2tf workarounds**, not PAI-specific requirements

---

**Step 5: Export to TorchScript (optional, for C++ deployment)**

If the user needs TorchScript (for C++ environments, PyTorch Serve):

```python
# After BPA + CPA cleanup
model.eval()

# Method 1: Tracing (recommended, usually works)
example_input = torch.randn(1, 3, 224, 224)
traced_model = torch.jit.trace(model, example_input)
traced_model.save('model_traced.pt')
print("✓ Exported TorchScript via tracing")

# Method 2: Scripting (if tracing fails due to control flow)
# Use this if your model has if/for statements in forward()
try:
    scripted_model = torch.jit.script(model)
    scripted_model.save('model_scripted.pt')
    print("✓ Exported TorchScript via scripting")
except Exception as e:
    print(f"Scripting failed: {e}")
    print("Use tracing instead (Method 1)")
```

**Load in C++:**
```cpp
#include <torch/script.h>
torch::jit::script::Module module = torch::jit::load("model_traced.pt");
```

---

**Common Issues and Solutions**

**Issue: "ONNX export fails with 'symbolic not implemented'"**
- **PAI-related?** No - general PyTorch/ONNX issue
- **Cause**: Your model uses an operator that doesn't have ONNX symbolic mapping
- **Fix**: Check which layer is failing. Sometimes custom operations or very new PyTorch ops don't have ONNX support
- **Workaround**: Rewrite the operation using supported ops, or use TorchScript instead

**Issue: "TFLite quantization shows fully_quantize: 0"**
- **PAI-related?** No - onnx2tf/TFLite issue
- **Cause**: Model has standalone Constant tensors that onnx2tf generates
- **Fix**: Run `onnxsim.simplify()` before `onnx2tf` to fold constants into consuming ops
- **Verification**: Look for "fully_quantize: 1" in the conversion output

**Issue: "MaxPool with ceil_mode produces PartitionedCall in TF"**
- **PAI-related?** No - PyTorch to TFLite conversion issue
- **Cause**: PyTorch `MaxPool(ceil_mode=True)` creates ops that TFLite can't trace through
- **Fix**: Pad your input to even dimensions before MaxPool, then use `ceil_mode=False` and `stride=2`
- **Example**: See lines 489-494 in [train.py](https://github.com/PerforatedAI/PerforatedAI/blob/main/examples/submitted_projects/perforated-impulse-nn-block/train.py)

**Issue: "Exported model is much larger than PyTorch checkpoint"**
- **PAI-related?** No - normal for all ONNX/TFLite exports
- **Cause**: Normal - ONNX/TFLite store the full compute graph, not just weights
- **Solution**: For smallest size, use INT8 quantized TFLite (typically 4× compression)

**Issue: "Accuracy drops after export"**
- **PAI-related?** Possibly - verify BPA/CPA were applied correctly
- **Cause**: Usually quantization (INT8), sometimes numerical precision differences, rarely incomplete cleanup
- **Fix**: 
  - **First**: Verify BPA + CPA were applied (check model output matches before/after cleanup with same input)
  - Compare float32 TFLite vs INT8 - if INT8 is the problem, adjust quantization or use float16
  - For ONNX, try `opset_version=11` or higher

**Issue: "Model with BatchNorm fails to export"**
- **PAI-related?** No - general PyTorch export issue
- **Cause**: BatchNorm in eval mode should fold into previous conv layer but sometimes doesn't
- **Fix**: Call `model.eval()` before BPA/CPA cleanup. The cleanup folds BatchNorm automatically

---

**Reference Implementation**

For a complete working example that exports to ONNX and TFLite (including INT8 quantization), see:
- [examples/submitted_projects/perforated-impulse-nn-block/train.py](https://github.com/PerforatedAI/PerforatedAI/blob/main/examples/submitted_projects/perforated-impulse-nn-block/train.py) (lines 1006-1220)

**What's PAI-specific in this example:**
- BPA + CPA cleanup (lines 1006-1011) - **REQUIRED**

**What's Edge Impulse/TFLite-specific (NOT PAI requirements):**
- Output suppression - just keeps console clean
- ONNX simplification (lines 1188-1192) - workaround for onnx2tf INT8 quantization
- MaxPool padding tricks (lines 489-494, 523-529) - workaround for TFLite PartitionedCall issue
- Dynamic batch size handling - Edge Impulse requirement
- INT8 quantization with calibration - deployment optimization choice
- ONNX simplification (lines 1188-1192)
- TFLite conversion with INT8 quantization (lines 1195-1220)
- Handling Edge Impulse deployment requirements

---

**Summary Checklist**

**PAI-specific requirements (MUST do):**
- ✅ Applied `BPA.blockwise_network()` 
- ✅ Applied `CPA.refresh_net()`
- ✅ Model in eval mode (`model.eval()`)

**Standard PyTorch export practices (recommended):**
- ✅ Model on CPU (`model.cpu()`) - optional, can export on GPU
- ✅ Created dummy input with correct shape
- ✅ Tested model output matches before/after cleanup (optional but helpful for debugging)

**For ONNX:**
- ✅ Set `opset_version=11` or higher (10 works too, just older)
- ✅ Set `dynamo=False` to use legacy exporter (better compatibility)
- ✅ Verified export with ONNX Runtime

**For TFLite (onnx2tf workarounds, not PAI-specific):**
- ✅ Ran `onnxsim.simplify()` on ONNX model (ONLY if doing INT8 quantization)
- ✅ Converted with `onnx2tf`
- ✅ Created float32 TFLite baseline (no simplification needed)
- ✅ (Optional) Created INT8 quantized version with representative dataset

**For TorchScript:**
- ✅ Used `torch.jit.trace()` (or `script()` if tracing fails)
- ✅ Saved `.pt` file for C++ loading

---

## Core Concepts

### What are Artificial Dendrites?

In biological neurons, dendrites perform computation before signals reach the cell body. PerforatedAI adds artificial dendrites to neural network layers, enabling:

- **Dynamic Architecture Growth**: Automatically adds dendrites where needed during training
- **Improved Accuracy**: Better feature representation through dendritic computation
- **Minimal Code Changes**: Wrap your existing PyTorch model with ~10 lines of code

### Architecture

- **PAINeuronModule**: Wrapper that converts a standard PyTorch module (Conv2d, Linear, etc.) into one that can have dendritic copies
- **PAIDendriteModule**: Container for all dendrite modules added to a neuron module
- **Dendrite-to-Neuron Weights**: Learned parameters controlling how dendrite outputs combine with main neuron output

---

**For detailed guidance:**
- Say **"Perforate my model"** to start the interactive setup process
- Say **"Debug my perforated model"** to debug or optimize an existing integration  
- Say **"Analyze my perforated results"** to review your training outputs and get optimization recommendations (uses perforatedai-analyze skill)
- Say **"Load my perforated model for inference"** to deploy a trained model for inference or fine-tuning without dendrite additions
- Say **"Export my perforated model"** to export a trained model to ONNX, TFLite, or TorchScript for deployment on non-PyTorch platforms
