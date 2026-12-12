<div align="center">

<img src="assets/logo.png" width="800" alt="Perforated AI" />

### Better accuracy, smaller models, less data - enabled by perforated learning

<p>
<a href="https://pypi.python.org/pypi/perforatedai"><img src="https://img.shields.io/pypi/v/perforatedai" /></a>
<a href="https://pypi.python.org/pypi/perforatedai"><img src="https://img.shields.io/pypi/dm/perforatedai" /></a>
<a href="https://github.com/PerforatedAI/PerforatedAI"><img src="https://img.shields.io/github/stars/PerforatedAI/PerforatedAI" /></a>
<img src="https://img.shields.io/badge/python-3.7%2B-blue?logo=python" />
<img src="https://img.shields.io/badge/code%20style-black-000000.svg" />
<img src="https://img.shields.io/badge/PRs-welcome-brightgreen.svg" />
<a href="https://github.com/PerforatedAI/PerforatedAI/blob/main/LICENSE"><img src="https://img.shields.io/github/license/PerforatedAI/PerforatedAI" /></a>
</p>

</div>

---

## Introduction

Perforated is a data-efficiency layer for machine learning that adds artificial **dendrites** to your neural network. By adding neuron-specific learning signals during training, Perforated helps models achieve higher accuracy with fewer parameters, less data, and lower deployment costs. It integrates directly into existing PyTorch workflows with minimal code changes. Perforated is part of the [PyTorch Landscape][pytorch-landscape].

## 📊 Key Results

- **Up to 70% accuracy improvements** on challenging tasks
- **Up to 90% compression** without sacrificing accuracy
- **50% reduction in data requirements** for similar accuracy scores

> These results come from the full **Perforated Backpropagation™** system, available in the [full Perforated AI Suite][contact-us]. [Resources][resources] and our [published paper][arxiv] include full benchmark methodology.

## 🚀 Quick Start

**Requirements:** Python 3.7+ · PyTorch 1.9+

```bash
pip install perforatedai
```

Integrate PAI into your training script with these five steps:

```python
from perforatedai import globals_perforatedai as GPA
from perforatedai import utils_perforatedai as UPA
import torch

model = YourModel()

# 1. Wrap your model after initialization
model = UPA.perforate_model(model)

# 2. Register your optimizer
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
GPA.pai_tracker.set_optimizer_instance(optimizer)

# 3. Run until dendritic optimization completes (replace your training loop with while True)
while True:
    train(model, optimizer)
    val_score = validate(model)

    # 4. Report validation score and handle model restructuring
    model, restructured, training_complete = GPA.pai_tracker.add_validation_score(val_score, model)
    model = model.to(device)  # re-send to device if PAI restructured the model

    # 5. React to PAI's outcome - exit when done, or reset optimizer after restructuring
    if training_complete:
        # Best model has been saved - training is done!
        break
    elif restructured:
        # Model was restructured with new dendrites - reinitialize optimizer (and scheduler) using your initial setup
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        GPA.pai_tracker.set_optimizer_instance(optimizer)
```

Need help with integration? See the [API documentation][api-docs] for full integration details, including how to use our [AI agent skills][agent-skills] or [MCP server][mcp-server] for AI coding assistants to get instant guidance.

## 🤖 AI Agent Skills

Prefer to let your AI coding assistant do the integration? This repo ships a set of [**Agent Skills**][agent-skills] - portable `SKILL.md` workflows that work across **Claude Code, GitHub Copilot, Codex, and Cursor**. To install them, open a terminal in the root folder of the project you want to perforate and run the commands below. It uses `npx` (bundled with Node.js) to fetch and install the skills for you in a single line. Once the skills are installed, just say _"Perforate my model"_ to get started.
 
```
pip install perforatedai   # install the package
# Swap claude-code for your agent after -a. The -s '*' part installs every skill.
npx skills add PerforatedAI/PerforatedAI -a claude-code -s '*'   # agent options: claude-code | github-copilot | codex | cursor
```
 
Your agent then analyzes your model, adds the ~10 lines of integration, and helps you debug and analyze results. See **[skills/README.md][agent-skills]** for the full skill list, manual-install steps, and trigger phrases.

### Claude Code Plugin (PAI Model Viewer)

Claude Code users can also install the **pai-model-viewer** plugin, which adds a live model-tree pane that shows each module color-coded by its PAI role (teal = perforated, gray = tracked, amber = plain) and auto-updates whenever `pai_config.json` changes:

```
/plugin install pai-model-viewer --marketplace PerforatedAI/PerforatedAI
```

After installing, run `/pai-model-viewer` in Claude Code to open the pane, or just tell Claude _"configure &lt;your script&gt;"_ and it launches the interactive TUI, writes `pai_config.json`, and the pane refreshes automatically.

## 💡 Examples

PAI works with many popular architectures and frameworks:

### Base Examples

- **[MNIST][mnist-example]** - Classic computer vision with dendritic enhancement
- **[TD3 Reinforcement Learning][td3-example]** - Continuous control with dendrites

### Advanced Examples

- **[ImageNet ResNet-18][imagenet-example]** - ResNet-18 with dendritic optimization ([pretrained model on Hugging Face][huggingface-model])
- **[Edge Impulse Block][edge-impulse-example]** - Keyword spotting in audio; across 800 hyperparameter sweeps, dendritic models were consistently more accurate at every parameter count

### Framework Integration

- **[PyTorch Lightning][lightning-example]** - Using PAI with popular training frameworks
- **[Hugging Face][hf-example]** - Transformer models with dendritic layers

<br>

> 📂 **[Browse all examples →][all-examples]** dozens more spanning vision, NLP, reinforcement learning, and community hackathon projects.

## 🧠 How It Works

Traditional artificial neurons are **point neurons** - they simply sum weighted inputs and apply an activation function. Real biological neurons have **dendrites** - branching structures that perform sophisticated computations before signals reach the cell body.

**Perforated AI** adds dendritic modules to artificial neurons:

1. **Automatic Perforation**: PAI analyzes your network and perforates it with dendrites for selected modules
2. **Validation-Driven Growth**: Identifies when to add dendrites based on validation score improvements
3. **Optimized Training**: Automatically adjusts learning rates for optimal dendritic optimization
4. **Multi-Layer Support**: Unlike other dendritic methods, PAI works on multiple neuron layers simultaneously

This approach delivers:

- **Significant accuracy improvements** on challenging tasks
- **Superior parameter efficiency** compared to standard scaling
- **Reduced data requirements** for achieving target performance
- **Robustness to noise** - particularly effective in real-world conditions
- **Drop-in compatibility** - works with existing PyTorch code

See our [Papers](./papers) directory for detailed comparisons with other dendritic learning methods.

## 📚 Documentation

| Resource                                   | Description                             |
| ------------------------------------------ | --------------------------------------- |
| [API Documentation][api-docs]              | Detailed integration instructions       |
| [Customization Guide][customization-guide] | Advanced configuration options          |
| [Output Guide][output-guide]               | Understanding training visualizations   |
| [Papers][papers]                           | Research comparisons and published work |

## 💎 Need more? Consider the full Perforated AI Suite

This repository is the open-source version of Perforated AI under Apache 2.0 - the dendritic architecture, trained with standard backpropagation. Free to use, fully self-serve.

For larger performance gains and a smoother setup experience, we also offer a commercial version that adds:

- **Perforated Backpropagation™** - our patented training algorithm (replaces standard backprop) that produces our headline accuracy, compression, and data-efficiency results
- **[Perforated Studio](./studio_install/QUICKSTART.md)** - a GUI for configuring runs and inspecting results, so you can get up and running without hand-rolling the integration in code

[Get in touch][get-started] to learn more about the commercial version.

## 🤝 Contributing

We welcome all contributions from the community!

**Adding Examples:**

- Follow the [MNIST example][mnist-example] template
- Include before/after results with visualizations
- Provide complete running instructions
- Provide baseline code as `NAME.py` and perforated code as `NAME_perforated.py`

**Reporting Issues:**

- [GitHub Issues][github-issues]
- support@perforatedai.com

**Modifying Code:**

- Describe what the change does and the benefit it provides
- Use Black Python formatting
- Include comments within code to describe processes

## 💬 Community

- 💬 [Discord][discord] - Get help and share results
- 📧 [Newsletter][newsletter] - Stay updated on dendritic AI research
- 🤝 [LinkedIn][linkedin] - Follow our latest developments
- 🤗 [Hugging Face][huggingface] - Try our pretrained models on your datasets

## Citation

If you use Perforated AI in your research, please cite:

```bibtex
@article{brenner2025perforated,
  title={Perforated Backpropagation: A Neuroscience Inspired Extension to Artificial Neural Networks},
  author={Brenner, Rorry and Itti, Laurent},
  journal={arXiv preprint arXiv:2501.18018},
  year={2025}
}
```

## Python Version Support

We support Python 3.7+ and PyTorch 1.9+. We are committed to supporting Python versions for at least six months after their official end-of-life (EOL) date.

## License

[Apache License 2.0][license-url]

# Alternative Training Mechanisms

Not a Contribution. If you would like to get additional performance boosts from dendritic architectures through Perforated Backpropagation<sup>TM</sup> please get in touch at [perforatedai.com](https://www.perforatedai.com/get-started). Details on this approach can be found in our [original paper](https://arxiv.org/pdf/2501.18018). This open source code does not include the perforatedbp library and the perforated_backpropagation variable is set to False so the functions of that library will not be called without a license. The Perforated Backpropagation libraries and functionality are not part of this release, are not a contribution to this release, and are not released under any open source license.

---

[all-examples]: ./examples/README.md
[arxiv]: https://arxiv.org/pdf/2501.18018
[api-docs]: ./api/README.md
[case-studies]: https://www.perforatedai.com/case-studies
[agent-skills]: ./skills/README.md
[contact-us]: https://www.perforatedai.com/contact
[customization-guide]: ./api/customization.md
[discord]: https://discord.gg/Fgw3FG3Hzt
[edge-impulse-example]: ./examples/submitted_projects/perforated-impulse-nn-block
[get-started]: https://www.perforatedai.com/get-started
[github-issues]: https://github.com/PerforatedAI/PerforatedAI/issues
[github-url]: https://github.com/PerforatedAI/PerforatedAI
[hf-example]: ./examples/library_examples/huggingface
[huggingface]: https://huggingface.co/perforated-ai
[huggingface-model]: https://huggingface.co/perforated-ai/resnet-18-perforated-cascor
[imagenet-example]: ./examples/imagenet
[license-url]: ./LICENSE
[lightning-example]: ./examples/library_examples/pytorch_lightning
[linkedin]: https://www.linkedin.com/company/perforated-ai
[mcp-server]: https://github.com/PerforatedAI/PerforatedAI/blob/main/api/MCP_INSTALL.md
[mnist-example]: ./examples/base_examples/mnist
[newsletter]: https://www.perforatedai.com/contact
[papers]: ./papers
[pypi-url]: https://pypi.python.org/pypi/perforatedai
[pytorch-landscape]: https://landscape.pytorch.org/
[output-guide]: ./api/output.md
[resources]: https://www.perforatedai.com/resources
[td3-example]: https://github.com/PerforatedAI/PerforatedAI/tree/main/examples/reinforcement_learning/td3_cheetah
