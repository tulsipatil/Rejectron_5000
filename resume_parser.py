import re
from collections import OrderedDict
from pathlib import Path

try:
    import pdfplumber
    PDF_AVAILABLE = True
except ImportError:
    PDF_AVAILABLE = False
    print("Warning: pdfplumber not installed. PDF parsing disabled.")

# Common resume section headers
SECTION_HEADERS = [
    "summary", "professional summary", "profile", "objective",
    "experience", "work experience", "employment", "professional experience",
    "education", "academic background",
    "skills", "technical skills", "core competencies",
    "projects", "notable projects",
    "certifications", "certificates",
    "awards", "honors", "achievements",
    "publications",
    "volunteer", "volunteering"
]

def extract_text_from_pdf(pdf_path):
    """Extract text from PDF file using pdfplumber."""
    if not PDF_AVAILABLE:
        raise ImportError("pdfplumber is required for PDF parsing. Install it with: pip install pdfplumber")
    
    text_parts = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text_parts.append(page_text)
    
    return "\n\n".join(text_parts)

def clean_text(text):
    """Clean and normalize text."""
    # Normalize whitespace
    text = re.sub(r'\s+', ' ', text)
    # Normalize newlines
    text = re.sub(r'\n\s*\n', '\n\n', text)
    # Remove excessive spacing
    text = text.strip()
    return text

def split_into_sections(text):
    """
    Split resume text into sections based on common headers.
    Returns OrderedDict of {section_name: content}.
    """
    sections = OrderedDict()
    
    # Create regex pattern for section headers
    header_pattern = r'(?:^|\n)(' + '|'.join([re.escape(h) for h in SECTION_HEADERS]) + r')(?:\s*[:\-]?\s*|\n)'
    
    # Find all section header matches
    matches = list(re.finditer(header_pattern, text, re.IGNORECASE))
    
    if not matches:
        # No clear sections found, return entire text as "Full Resume"
        sections["Full Resume"] = text
        return sections
    
    # Extract sections
    for i, match in enumerate(matches):
        section_name = match.group(1).strip().title()
        start_pos = match.end()
        
        # Find end position (start of next section or end of text)
        if i < len(matches) - 1:
            end_pos = matches[i + 1].start()
        else:
            end_pos = len(text)
        
        section_content = text[start_pos:end_pos].strip()
        
        if section_content:
            sections[section_name] = section_content
    
    # If we found sections but missed the beginning (like contact info/name)
    if matches and matches[0].start() > 50:
        header_content = text[:matches[0].start()].strip()
        if header_content:
            sections_copy = OrderedDict()
            sections_copy["Contact Information"] = header_content
            sections_copy.update(sections)
            sections = sections_copy
    
    return sections

def parse_resume(input_data):
    """
    Parse resume from PDF path or text string.
    
    Args:
        input_data: Either a file path (str) to PDF or raw text content
        
    Returns:
        tuple: (sections_dict, combined_text)
    """
    # Determine input type
    if isinstance(input_data, (str, Path)):
        path = Path(input_data)
        if path.exists() and path.suffix.lower() == '.pdf':
            # Extract from PDF
            text = extract_text_from_pdf(path)
        else:
            # Treat as raw text
            text = str(input_data)
    else:
        text = str(input_data)
    
    # Clean the text
    cleaned_text = clean_text(text)
    
    # Split into sections
    sections = split_into_sections(cleaned_text)
    
    return sections, cleaned_text

def get_section_summary(sections):
    """Generate a summary of parsed sections."""
    summary = []
    for section_name, content in sections.items():
        word_count = len(content.split())
        summary.append(f"- {section_name}: {word_count} words")
    return "\n".join(summary)

# Test function
if __name__ == "__main__":
    # Example usage
    sample_text = """
    John Doe
    john.doe@email.com | (555) 123-4567
    
    PROFESSIONAL SUMMARY
    Experienced software engineer with 5+ years in full-stack development.
    
    EXPERIENCE
    Senior Developer at Tech Corp
    - Led team of 5 developers
    - Improved system performance by 40%
    
    EDUCATION
    BS Computer Science, State University, 2018
    
    SKILLS
    Python, JavaScript, React, Node.js, AWS
    """
    
    sections, combined = parse_resume(sample_text)
    print("Parsed Sections:")
    print(get_section_summary(sections))
