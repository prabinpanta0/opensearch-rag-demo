import os
import warnings
from dotenv import load_dotenv
from langchain_community.vectorstores import OpenSearchVectorSearch
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

warnings.filterwarnings("ignore", category=UserWarning)

load_dotenv()


embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
)


OPENSEARCH_URL = "https://localhost:9200"

opensearch_user = os.getenv("OPENSEARCH_USER")
opensearch_password = os.getenv("OPENSEARCH_PASSWORD")
HTTP_AUTH = (opensearch_user, opensearch_password)

vector_store = OpenSearchVectorSearch(
    opensearch_url=OPENSEARCH_URL,
    index_name="quali_onboarding_index",
    embedding_function=embeddings,
    http_auth=HTTP_AUTH,
    use_ssl=True,
    verify_certs=False,
    engine="lucene"
)


documents = [

Document(
page_content="""
CRB is a sponsor bank providing regulated banking infrastructure to fintech companies.
Because CRB is the regulated entity, it is responsible for compliance with financial
crime, AML, and operational risk regulations.
""",
metadata={
"doc_type": "background",
"section": "CRB Overview",
"source": "prd"
}
),

Document(
page_content="""
Partners are external fintech companies that want to launch financial products
using CRB infrastructure such as accounts, cards, or payment services.
Partners operate under CRB's regulatory umbrella and must pass compliance onboarding.
""",
metadata={
"doc_type": "background",
"section": "Partner Definition",
"source": "prd"
}
),

Document(
page_content="""
During onboarding, partners must submit documents including AML policies,
security controls, ownership structures, and fraud prevention frameworks.
CRB analysts evaluate these documents to ensure regulatory compliance.
""",
metadata={
"doc_type": "onboarding_requirement",
"section": "Required Documents",
"source": "prd"
}
),

Document(
page_content="""
AML policies must define procedures for suspicious activity monitoring,
customer risk scoring, sanctions screening, and escalation procedures.
Policies must align with regulatory expectations and internal compliance standards.
""",
metadata={
"doc_type": "policy_requirement",
"domain": "AML",
"source": "rulebook"
}
),

Document(
page_content="""
Security documentation must demonstrate controls around encryption,
access management, audit logging, and incident response procedures.
Evidence should include architectural diagrams and control descriptions.
""",
metadata={
"doc_type": "policy_requirement",
"domain": "Security",
"source": "rulebook"
}
),

Document(
page_content="""
Oracle agents evaluate partner documentation against domain rulebooks.
Each oracle produces preliminary findings, evidence citations, and explanations
but does not make final compliance decisions.
""",
metadata={
"doc_type": "system_architecture",
"section": "Oracle Agents",
"source": "prd"
}
),

Document(
page_content="""
Human compliance analysts review oracle findings and make final onboarding
decisions. They may approve, reject, or override preliminary findings.
All final decisions must be attributed to a human reviewer.
""",
metadata={
"doc_type": "governance",
"section": "Human Review",
"source": "prd"
}
),

]


splitter = RecursiveCharacterTextSplitter(
chunk_size=400,
chunk_overlap=50
)

docs = splitter.split_documents(documents)

print(f"Prepared {len(docs)} chunks")


vector_store.add_documents(docs)

print("Seed data uploaded successfully")