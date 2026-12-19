# LearnLLM — Offline Educational AI Assistant

**Global Engineering Capstone — ECEP 405**  
**Team 2 | Fall 2026**

## 1. Project Overview

LearnLLM is an offline educational AI application designed to help students transform informal study notes into organized and understandable learning material.

The project addresses educational accessibility challenges, particularly limited internet connectivity and the needs of learners with low vision.

The application combines a locally running large language model with an educational knowledge base to generate study material without relying on cloud-based AI services.

## 2. Main Features

- Offline AI inference after initial setup.
- Study note summarization and organization.
- Support for structured notes, paragraphs and conversational questions.
- Correction of common scientific misconceptions.
- Local textbook information retrieval.
- Display of retrieved textbook references.
- Adjustable text size.
- Light and dark display modes.
- Copyable study notes.
- Rejection of queries when insufficient relevant textbook material is retrieved.
- One-click Windows application launcher.
- GPU and CPU inference options.
- Automatic hardware detection and launcher selection.
- Offline mathematical equation rendering using KaTeX.
- Step-by-step solutions to numerical problems.
- Detailed explanations of scientific concepts.
- Adaptive response formatting based on student input.


## 3. System Architecture

LearnLLM uses Retrieval-Augmented Generation (RAG) to combine information retrieval with language model generation.

The application follows this workflow:

1. The student enters notes through the web interface.
2. The frontend sends the input to the local FastAPI backend.
3. The backend constructs search queries from the student's input.
4. The embedding model converts the queries into numerical vectors.
5. FAISS searches the local knowledge base for relevant textbook passages.
6. Retrieved passages are combined with the student's notes to construct a prompt.
7. The language model generates organized study material.
8. The frontend displays the response and retrieved textbook references.

All core processing takes place locally on the user's computer.

## 4. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Backend development |
| PyTorch | Machine learning and model inference |
| CUDA | GPU acceleration |
| Hugging Face Transformers | Language model loading and generation |
| Hugging Face Datasets | Dataset preparation |
| Qwen3-4B-Instruct-2507 | Final language model |
| BitsAndBytes | 4-bit model quantization |
| PEFT and LoRA | Experimental parameter-efficient fine-tuning |
| Sentence Transformers | Semantic text embeddings |
| all-MiniLM-L6-v2 | Embedding model |
| FAISS | Vector similarity search |
| PyMuPDF | Textbook PDF extraction |
| NumPy | Numerical operations |
| FastAPI | Local backend API |
| Uvicorn | Local application server |
| HTML, CSS and JavaScript | User interface |
| Jupyter Notebook | Research and experimentation |
| Windows Batch | Application launcher |
| KaTeX | Offline mathematical equation rendering |
| llama.cpp | Local CPU-based language model inference |
| GGUF | Quantized model format for CPU inference |

## 5. Local Knowledge Base

The current knowledge base contains material from two OpenStax textbooks:

- Biology 2e
- College Physics 2e

Textbook content was extracted, cleaned, divided into token-aware passages and converted into numerical embeddings.

| Property | Value |
|---|---:|
| Textbooks | 2 |
| Biology passages | 4,577 |
| Physics passages | 4,556 |
| Total passages | 9,133 |
| Embedding dimensions | 384 |
| Vector index | FAISS IndexFlatIP |

The knowledge base uses normalized embeddings and similarity-based retrieval to identify relevant educational material.

## 6. Model Development

The development process involved multiple stages of experimentation.

An initial Qwen2.5-1.5B-Instruct model was evaluated using educational inputs. A QLoRA fine-tuning experiment was conducted using samples from the SciQ and SciTLDR datasets.

Although fine-tuning reduced validation loss, qualitative testing revealed inconsistent generation quality, repetition and scientific inaccuracies.

The final application therefore uses the pretrained Qwen3-4B-Instruct-2507 model with retrieval-augmented generation rather than the experimental fine-tuned adapter.

The final model uses 4-bit quantization to reduce GPU memory requirements.

## 7. Development Notebooks

| Notebook | Purpose |
|---|---|
| 01_data_preparation.ipynb | Dataset collection and preparation |
| 02_model_testing.ipynb | Initial language model evaluation |
| 03_fine_tuning.ipynb | Experimental QLoRA fine-tuning |
| 04_knowledge_base.ipynb | Textbook processing and vector indexing |
| 05_rag_pipeline.ipynb | Initial RAG implementation |
| 06_model_optimization.ipynb | Knowledge base and retrieval improvements |
| 07_final_rag_pipeline.ipynb | Final model selection and pipeline evaluation |

## 8. Application Files

| File or Directory | Purpose |
|---|---|
| rag_engine.py | Core retrieval and generation engine |
| server.py | FastAPI backend server |
| frontend/FrontEnd.html | Application interface |
| knowledge_base/ | Local educational resources and vector indexes |
| models/ | Experimental model artifacts |
| launch_browser.py | Automatic browser launching |
| Start_LearnLLM.bat | Windows application launcher |
| .venv/ | Local Python virtual environment |
| File or Directory | Purpose |
|---|---|
| rag_engine.py | GPU retrieval and generation engine |
| cpu_rag_engine.py | CPU retrieval and generation engine |
| server.py | GPU FastAPI backend |
| server_cpu.py | CPU FastAPI backend |
| detect_hardware.py | Hardware detection |
| frontend/FrontEnd.html | Application interface |
| frontend/vendor/katex/ | Offline mathematical rendering library |
| knowledge_base/ | Educational resources and vector indexes |
| models/ | Local model artifacts |
| inference_engine/ | Local CPU inference binaries |
| launch_browser.py | Automatic browser launching |
| launch_cpu.py | CPU inference initialization |
| Start_LearnLLM.bat | Original application launcher |
| Start_LearnLLM_Auto.bat | Automatic hardware-based launcher |
| Start_LearnLLM_GPU.bat | GPU application launcher |
| Start_LearnLLM_CPU.bat | CPU application launcher |
| requirements.txt | Core Python dependencies |
| requirements_dev.txt | Development dependencies |
| .venv/ | Local Python virtual environment |

The final language model and embedding model are loaded from the local Hugging Face cache.

## 9. Development and Testing Environment

The prototype was developed and tested using:

- Windows
- ASUS TUF F15 laptop
- Intel Core i7 processor
- NVIDIA GeForce RTX 4070 Laptop GPU
- 8 GB GPU memory
- 16 GB system memory
- Python 3.13
- CUDA-enabled PyTorch
- Python 3.13.2

These specifications describe the tested development environment and are not established minimum system requirements.

## 10. Running the Application

### Existing configured environment

1. Open the project directory.
2. Double-click Start_LearnLLM.bat.
3. Wait for the local AI model and knowledge base to initialize.
4. The application will automatically open in the default browser.
5. Enter study notes and select Generate study notes.

### Repository Distribution and Setup Status

This repository contains the LearnLLM application source code,
development notebooks, frontend assets and dependency specifications.

The following components are intentionally excluded from version control:

- Python virtual environments.
- Downloaded language models and model weights.
- Original textbook PDFs.
- Generated textbook passages, embeddings and FAISS indexes.
- Precompiled CPU inference executables and libraries.
- Temporary files, caches and development backups.

These components must be downloaded or reconstructed locally before
the application can run.

The development notebooks document the model evaluation, knowledge
base construction and retrieval pipeline development processes.

The current repository represents a research and development prototype.
A fully automated installation process has not yet been implemented
or validated on a clean system.

Internet access is required for initial dependency and model downloads.
After successful configuration, the application is designed to operate
offline.


The application runs at:

http://127.0.0.1:8000

To stop the application, press Ctrl+C in the server terminal.

### Manual startup

Alternatively, open PowerShell in the project directory and execute:

```powershell
.\.venv\Scripts\python.exe -m uvicorn server:app --host 127.0.0.1 --port 8000
```

The current launcher requires the existing Python environment, knowledge base and locally downloaded models. A portable installation package has not been developed.

## 11. Testing and Evaluation

The application was evaluated through functional testing using structured notes, informal paragraphs, conversational questions and unsupported subjects.

Final offline testing was conducted after disconnecting the development laptop from Wi-Fi.

| Test | Functional Result |
|---|---|
| Offline application startup | Passed |
| Biology study note generation | Passed |
| Physics study note generation | Passed |
| Local textbook retrieval | Passed |
| Unsupported operating systems query | Passed |
| Light and dark mode | Passed |
| Adjustable text size | Passed |
| Response formatting | Passed |
| Copy response | Passed |
| Batch launcher | Passed |
| Automatic browser launching | Passed |

These results demonstrate prototype functionality. They do not establish comprehensive scientific accuracy or accessibility compliance.

## 12. Current Limitations

- The language model may generate inaccurate or misleading scientific explanations.
- Knowledge coverage is currently limited to biology and physics.
- Similarity-based retrieval may return irrelevant passages or fail to identify relevant material.
- Retrieved references do not independently verify every generated claim.
- Textbook extraction may lose mathematical notation, diagrams and formatting.
- Handwriting recognition and voice input are not currently implemented.
- Accessibility features have not undergone formal accessibility compliance testing.
- Performance on lower-end devices has not been evaluated.
- The application requires initial model and dependency downloads before offline use.
- The current launcher is not a standalone installer.
- Complex educational responses may contain inconsistent calculations
  or scientific inaccuracies.
- Longer responses may require additional processing time and memory.
- GPU and CPU response quality and performance have not been
  comprehensively compared.
- Markdown table rendering and copying formatted mathematical
  expressions require further improvement.
- Installation from a fresh repository clone has not been validated.



## 13. Future Improvements

- Expand the educational knowledge base to additional subjects.
- Improve retrieval relevance and factual accuracy.
- Introduce handwriting recognition and speech-to-text input.
- Optimize performance for devices with limited computational resources.
- Conduct usability testing with low-vision learners.
- Develop a portable application installation package.
- Improve mathematical notation rendering.
- Introduce more comprehensive model evaluation.
- Improve mathematical notation rendering.
- Extend mathematical rendering and Markdown formatting support.
- Develop automated model and knowledge base setup scripts.
- Introduce scientific answer validation and consistency checking.
- Establish standardized educational accuracy benchmarks.

## 14. Educational Resources and Attribution

OpenStax, Rice University.

- Biology 2e: https://openstax.org/details/books/biology-2e
- College Physics 2e: https://openstax.org/details/books/college-physics-2e

Access for free at openstax.org.

The textbook editions used in this prototype are licensed under Creative Commons Attribution-NonCommercial-ShareAlike 4.0.

https://creativecommons.org/licenses/by-nc-sa/4.0/

This project was developed as an academic, noncommercial prototype. Dataset, model and textbook licensing requirements must be reviewed before redistribution or commercial deployment.

### Third-Party Software

LearnLLM uses KaTeX for local mathematical equation rendering.

- KaTeX: https://github.com/KaTeX/KaTeX
- Software license: MIT
- Version: 0.16.22

LearnLLM also uses llama.cpp for local CPU inference.

- llama.cpp: https://github.com/ggml-org/llama.cpp

Third-party components remain subject to their respective licenses.


## 15. Conclusion

LearnLLM demonstrates the feasibility of combining a locally running language model, semantic information retrieval and an accessibility-oriented user interface to provide educational assistance without continuous internet access.

The prototype establishes a foundation for future development of more accessible and resource-efficient educational AI systems.


## Problem Statement and Target Audience

Access to quality educational resources remains a challenge for students facing unreliable internet connectivity, financial constraints, limited technological resources and visual impairments.

Many existing AI-powered educational tools depend on continuous internet access and cloud-based infrastructure. This creates additional barriers for students in environments where connectivity is unreliable or expensive.

LearnLLM aims to address these challenges by providing a locally operating educational assistant capable of transforming informal notes into organized study material.

### Target Audience

- Students with limited or unreliable internet access.
- Learners with low vision who benefit from adjustable text sizes and display settings.
- Students studying introductory STEM subjects.
- Educational institutions exploring offline learning technologies.
- Students seeking affordable alternatives to subscription-based educational AI services.

## Design Requirements

The project's design requirements were established by considering educational accessibility, technical feasibility and the challenges faced by learners across different geographical regions.

| Identified Challenge | Design Requirement | Implementation Status |
|---|---|---|
| Unreliable internet connectivity | Offline application functionality | Implemented |
| Limited computational resources | Resource-efficient AI inference | Partially implemented through quantization |
| Unstructured student notes | Flexible natural language input | Implemented |
| Difficulty understanding scientific concepts | AI-assisted explanation and summarization | Implemented |
| Limited access to educational resources | Local educational knowledge base | Implemented |
| Visual accessibility barriers | Adjustable text size and display modes | Implemented |
| Different input preferences | Typed, handwritten and voice input | Typed input implemented |
| AI-generated misinformation | Retrieval of relevant educational references | Partially implemented |
| Technical complexity | Simplified application startup | Implemented |
| Financial accessibility | Reduced dependence on paid cloud services | Implemented at prototype level |

These requirements guided the development of the prototype. Requirements that have not been fully satisfied remain opportunities for future development.



```mermaid
flowchart TD
    A[Student Input] --> B[LearnLLM Frontend]
    B --> C[FastAPI Backend]
    C --> D[Adaptive Query Processing]
    D --> E[MiniLM Embedding Model]
    E --> F[FAISS Vector Search]

    K[(Local Educational Knowledge Base)] --> F

    F --> G{Relevant Passages Found?}

    G -->|Yes| H[Prompt Construction]
    G -->|No| I[Insufficient Knowledge Response]

    H --> J[Qwen3-4B Language Model]
    J --> L[Generated Study Notes]
    L --> M[Formatted Response and Sources]
    I --> M
    M --> B
```

## Quantitative Development Results

### Experimental Fine-Tuning

The initial Qwen2.5-1.5B-Instruct model underwent parameter-efficient fine-tuning using QLoRA. Educational question-answering and scientific summarization samples were used to evaluate the feasibility of adapting a smaller language model.

| Metric | Result |
|---|---:|
| Training samples | 496 |
| Validation samples | 96 |
| Training epochs | 1 |
| Trainable parameters | 2,179,072 |
| Percentage of trainable parameters | 0.141% |
| Initial validation loss | 2.1762 |
| Final validation loss | 1.6757 |
| Initial validation perplexity | 8.8131 |
| Final validation perplexity | 5.3424 |
| Saved adapter weights | 8.34 MiB |

Although validation loss and perplexity improved, qualitative testing revealed inconsistent response quality and repetition. Consequently, the experimental adapter was not selected for the final application.

### Knowledge Base Optimization

Two versions of the educational knowledge base were developed and evaluated.

| Metric | Version 1 | Version 2 |
|---|---:|---:|
| Total passages | 9,577 | 9,133 |
| Passages without identified heuristic quality issues | 6.32% | 67.71% |
| Passages with potentially incomplete endings | 81.32% | 20.49% |
| Passages with potentially incomplete beginnings | 52.38% | 13.36% |

The second version introduced improved text extraction, sentence-aware chunking, duplicate removal and content filtering.

These measurements represent automated text-quality indicators rather than independently verified factual accuracy.

### Final Model Performance

| Metric | Result |
|---|---:|
| Final model | Qwen3-4B-Instruct-2507 |
| Approximate model parameters | 4 billion |
| Quantization | 4-bit NF4 |
| Educational knowledge passages | 9,133 |
| Embedding dimensions | 384 |
| Average generation time | 12.03 seconds |
| Completed notebook generation samples | 3/3 |
| Final offline functional checks | 4/4 |

Generation time was measured across three supported notebook evaluation samples on the development laptop. These results are preliminary and should not be interpreted as comprehensive performance or accuracy benchmarks.


## Engineering Decisions and Trade-offs

Several architectural decisions were made throughout development to balance response quality, computational requirements, accessibility and offline functionality.

| Design Decision | Rationale | Trade-off |
|---|---|---|
| Local language model | Eliminates continuous internet dependency | Increased local hardware requirements |
| Retrieval-Augmented Generation | Provides relevant educational context | Response quality depends on retrieval quality |
| 4-bit model quantization | Reduces GPU memory consumption | Potential reduction in numerical precision |
| Qwen3-4B model selection | Improved qualitative performance during testing | Higher resource consumption than the initial model |
| CPU-based embedding inference | Preserves GPU memory for language generation | Potentially slower embedding computation |
| FAISS vector indexing | Enables efficient local similarity searches | Requires preprocessing and index storage |
| Sentence-aware chunking | Improves coherence of retrieved passages | More complex preprocessing pipeline |
| Adaptive query generation | Improves retrieval for different input formats | Additional retrieval operations |
| Similarity threshold | Reduces unsupported-topic responses | Relevant information may occasionally be rejected |
| Browser-based interface | Simplifies user interaction and development | Requires a running local server |
| Pretrained final model | Avoids observed limitations of the experimental adapter | Less direct task-specific customization |

The final architecture represents a practical compromise between educational usefulness, computational efficiency and development feasibility within the scope of an undergraduate capstone project.


## Privacy, Ethics and Responsible AI

LearnLLM was developed with consideration for responsible artificial intelligence and educational accessibility.

### Data Privacy

The application's core processing occurs locally on the user's device. Student notes are processed by the local backend and language model without requiring an external AI inference service.

This architecture reduces the need to transmit educational inputs to third-party cloud services. However, a comprehensive privacy and security audit has not been conducted.

### Responsible AI Usage

AI-generated educational material may contain inaccuracies, incomplete explanations or misleading information. LearnLLM is intended to supplement traditional educational resources rather than replace teachers, textbooks or independent learning.

Retrieved textbook references are provided to improve transparency and encourage students to consult original educational material. These references do not guarantee that every generated statement has been independently verified.

### Accessibility and Inclusion

The application includes adjustable text sizes and light and dark display modes to accommodate different visual preferences.

These features represent initial accessibility improvements rather than certified accessibility compliance. Future development should include direct usability testing with learners who have visual impairments.

### Educational Integrity

LearnLLM is intended to support understanding, revision and note organization. It should be used responsibly and in accordance with institutional academic integrity policies.

### Environmental and Economic Considerations

Local inference reduces dependence on continuously available cloud infrastructure and external AI subscriptions. However, local processing still consumes electricity and requires compatible computing hardware.

The environmental impact and long-term economic feasibility of the application have not yet been comprehensively evaluated.

## Market Positioning and Product Differentiation

LearnLLM is positioned as an accessibility-oriented educational AI prototype that prioritizes offline functionality, local educational resources and simplified student interaction.

Unlike educational AI services that require continuous communication with remote servers, LearnLLM performs its core inference and retrieval operations locally after initial setup.

### Proposed Value Proposition

- Educational assistance without continuous internet connectivity.
- Reduced dependence on external AI subscriptions.
- Integration of locally available educational resources.
- Adjustable visual settings for different learner preferences.
- Transparent display of retrieved textbook references.
- Local processing of student-provided notes.

### Potential Applications

- Educational institutions in areas with unreliable internet connectivity.
- Students requiring offline study assistance.
- Accessibility-focused educational technology initiatives.
- Independent learning and revision.
- Introductory STEM education.

These potential applications represent the project's intended market positioning. Commercial demand, willingness to pay and large-scale adoption have not been established through the technical prototype alone.


## Acknowledgments

This project was developed as part of the Fall 2026 Global Engineering Capstone course, ECEP 405.

The team acknowledges the guidance and support provided by the course instructors, participating universities, project supervisors and fellow students throughout the development process.

We also acknowledge the organizations and open-source communities whose resources supported the technical implementation:

- OpenStax and Rice University.
- Qwen development team.
- Hugging Face.
- PyTorch development community.
- Allen Institute for AI.
- Sentence Transformers development community.
- FAISS development community.
- FastAPI and Uvicorn development communities.
- Contributors to the Python open-source ecosystem.

The project demonstrates the importance of international collaboration, multidisciplinary engineering and responsible technological innovation in addressing educational accessibility challenges.


## Team Members and Contributions

LearnLLM was developed by an international, multidisciplinary team as part of the Global Engineering Capstone course. The project combines computer science, information systems, engineering, economics and business psychology to address educational accessibility challenges.

### Ayushman Ghosh — Computer Science

**Primary area: Artificial Intelligence and Backend Development**

- Educational dataset collection and preprocessing.
- Language model selection and evaluation.
- Experimental QLoRA fine-tuning.
- Local educational knowledge base development.
- Semantic embeddings and vector indexing.
- Retrieval-Augmented Generation pipeline development.
- GPU optimization and model quantization.
- Backend API development.
- Frontend and backend integration.
- Offline functionality testing.
- Application launcher development.
- Technical feasibility research and design requirements.
- Country comparison research.

### Joshua Sargunar — Computer Science

**Primary area: Frontend Development**

- Development of the original LearnLLM user interface.
- HTML, CSS and JavaScript implementation.
- Initial frontend communication with the backend API.
- Initial light and dark mode implementation.

### Matheus Ikki Yamashita — Control and Automation Engineering

**Primary area: Engineering Design and Research**

- Preliminary engineering design.
- Concept development and evaluation.
- PESTLE and SWOT analysis.
- Global educational accessibility research.
- Engineering decision-making and AHM calculations.
- Technical report preparation.
- Preparation of English and Portuguese sample educational material.

### Adrienne Salcedo — Information Systems

**Assigned area: User Research and Stakeholder Validation**

- Educational stakeholder engagement.
- Teacher and educational institution validation.
- Evaluation of user and accessibility requirements.

### Rose Evelyn Ebongo — Financial Economics

**Assigned area: Economic and Financial Feasibility**

- Project cost estimation.
- Affordability considerations.
- Evaluation of local pricing and economic constraints.

### Jasper Scharrenbroich — Business Psychology

**Individual contributions to be confirmed.**

### Collaborative Contributions

The project also incorporates research into educational barriers, international differences in educational access, product feasibility, accessibility requirements and potential adoption.

These multidisciplinary considerations informed the development of the final prototype.