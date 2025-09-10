import re

def make_chunks(text, sector, doc_type):
    """
    Splits text into sections based on known headers for each sector.
    Each chunk follows the minimal schema (_id, chunk_text, category, document_type).
    """
    section_patterns = {
        "loans": r'(?=Loan Amount:|Interest Rate:|Eligibility:|Tenure:|Repayment Options:|Benefits:|Documents Required:|General Terms:)',
        "insurance": r'(?=Coverage Amount:|Eligibility:|Exclusions:|Premium Payment Options:|Benefits:|Claim Process:|Documents Required:|General Terms:)'
    }

    # Step 1: Split text into sections
    if sector in section_patterns:
        sections = re.split(section_patterns[sector], text)
    else:
        sections = text.split("\n\n")  # fallback to paragraph splitting

    chunks = []
    chunk_id = 1

    # Step 2: Create chunk for each section
    for section in sections:
        section = section.strip()
        if not section:
            continue

        # Build chunk record in the required schema
        chunks.append({
            "_id": f"{sector}#{doc_type}#chunk{chunk_id}",
            "text": section,
            "category": sector,        # loans / insurance
            "document_type": doc_type  # homeloan / carloan / lifeinsurance / bikeinsurance
        })
        chunk_id += 1

    return chunks