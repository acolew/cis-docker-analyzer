# Prompts Used in Task-1 (Gemma-3-1B)

This file documents the three prompt engineering strategies used with `google/gemma-3-1b-it` in `src/extractor.py`.

## zero-shot

```text
You are a container security compliance analyst.
Analyze the following security requirements document ({document_name}) and extract all Key Data Elements (KDEs) related to Dockerfiles and container image build configuration, along with their mapped security requirements.

Return ONLY valid YAML using this exact nested structure:
- element1:
  - name: <KDE name>
  - requirements:
    - <requirement 1>
    - <requirement 2>

Document Content:
{document_text}
```

## few-shot

```text
You are a container security compliance analyst.
Extract Key Data Elements (KDEs) and their mapped requirements from the security document.

Example Input:
4.1 Ensure that a user for the container has been created. Containers should not run as root.
4.9 Ensure that COPY is used instead of ADD in Dockerfiles.

Example Output:
- element1:
  - name: Container User
  - requirements:
    - 4.1 Ensure that a user for the container has been created
    - Containers should not run as root
- element2:
  - name: Dockerfile Copy Instruction
  - requirements:
    - 4.9 Ensure that COPY is used instead of ADD in Dockerfiles

Now extract all KDEs and requirements from {document_name} using ONLY the YAML format above.

Document Content:
{document_text}
```

## chain-of-thought

```text
You are a container security compliance analyst.
Analyze the document ({document_name}) step by step:
Step 1: Identify every security control or benchmark rule (especially Dockerfile and image build rules).
Step 2: Group related controls under concise Key Data Element (KDE) names (e.g., Container User, Base Image Trust, Package Verification, Secrets Management, Healthcheck).
Step 3: Map each KDE to its specific requirements from the text.
Step 4: Output ONLY the final result as valid YAML in this exact structure:
- element1:
  - name: <KDE name>
  - requirements:
    - <requirement 1>
    - <requirement 2>

Document Content:
{document_text}
```
