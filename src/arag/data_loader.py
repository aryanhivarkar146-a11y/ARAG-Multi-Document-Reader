from pathlib  import Path
from typing import List, Any
from langchain_community.document_loaders import PyPDFLoader, TextLoader, CSVLoader
from langchain_community.document_loaders import Docx2txtLoader
from langchain_community.document_loaders.excel import UnstructuredExcelLoader
from langchain_community.document_loaders import JSONLoader
from langchain_core import documents
from langchain_community.document_loaders import SQLDatabaseLoader
from langchain_community.utilities import SQLDatabase

def load_all_documents(data_dir: str) -> List[Any]:
    """Load all PDF documents recursively from the given directory."""
    data_path = Path(data_dir).resolve()
    print(f"[DBUG] Data path : {data_path}")
    documents=[]

    pdf_files = list(data_path.rglob("**/*.pdf"))
    print(f"[DBUG] Found {len(pdf_files)} PDF file : {[str(f) for f in pdf_files]}")
    for pdf_file in pdf_files:
        print(f"[DBUG] Loading PDF file : {pdf_file}")
        try:
            loader = PyPDFLoader(str(pdf_file))
            loaded = loader.load()
            print(f"[DBUG] Loaded {len(loaded)} PDF docs from: {pdf_file}")
            documents.extend(loaded)
        except Exception as e:
            print(f"[DBUG] Error loading {pdf_file.name}: {e}")

    txt_files = list(data_path.rglob("**/*.txt"))
    print(f"[DBUG] Found {len(txt_files)} TXT file(s) : {[str(f) for f in txt_files]}")
    for txt_file in txt_files:
        print(f"[DBUG] Loading TXT file : {txt_file}")
        try:
            loader = TextLoader(str(txt_file), encoding="utf-8")
            loaded = loader.load()
            print(f"[DBUG] Loaded {len(loaded)} TXT docs from: {txt_file}")
            documents.extend(loaded)
        except Exception as e:
            print(f"[DBUG] Error loading {txt_file.name}: {e}")

    excel_files = list(data_path.rglob("**/*.xlsx")) + list(data_path.rglob("**/*.xls"))
    print(f"[DBUG] Found {len(excel_files)} Excel file(s) : {[str(f) for f in excel_files]}")
    for excel_file in excel_files:
        print(f"[DBUG] Loading Excel file : {excel_file}")
        try:
            loader = UnstructuredExcelLoader(str(excel_file), mode="elements")
            loaded = loader.load()
            print(f"[DBUG] Loaded {len(loaded)} Excel docs from: {excel_file}")
            documents.extend(loaded)
        except Exception as e:
            print(f"[DBUG] Error loading {excel_file.name}: {e}") 

    csv_files = list(data_path.rglob("**/*.csv"))
    print(f"[DBUG] Found {len(csv_files)} CSV file(s) : {[str(f) for f in csv_files]}")
    for csv_file in csv_files:
        print(f"[DBUG] Loading CSV file : {csv_file}")
        try:
            loader = CSVLoader(file_path=str(csv_file), encoding="utf-8")
            loaded = loader.load()
            print(f"[DBUG] Loaded {len(loaded)} CSV docs from: {csv_file}")
            documents.extend(loaded)
        except Exception as e:
            print(f"[DBUG] Error loading {csv_file.name}: {e}")               

    docx_files = list(data_path.rglob("**/*.docx"))
    print(f"[DBUG] Found {len(docx_files)} DOCX file(s) : {[str(f) for f in docx_files]}")
    for docx_file in docx_files:
        print(f"[DBUG] Loading DOCX file : {docx_file}")
        try:
            loader = Docx2txtLoader(str(docx_file))
            loaded = loader.load()
            print(f"[DBUG] Loaded {len(loaded)} DOCX docs from: {docx_file}")
            documents.extend(loaded)
        except Exception as e:
            print(f"[DBUG] Error loading {docx_file.name}: {e}")

    json_files = list(data_path.rglob("**/*.json"))
    print(f"[DBUG] Found {len(json_files)} JSON file(s) : {[str(f) for f in json_files]}")
    for json_file in json_files:
        print(f"[DBUG] Loading JSON file : {json_file}")
        try:
            loader = JSONLoader(
            file_path=str(json_file),
            jq_schema=".",
            text_content=False,
            )
            loaded = loader.load()
            print(f"[DBUG] Loaded {len(loaded)} JSON docs from: {json_file}")
            documents.extend(loaded)
        except Exception as e:
            print(f"[DBUG] Error loading {json_file.name}: {e}") 

    sql_files = list(data_path.rglob("**/*.sql"))
    print(f"[DBUG] Found {len(sql_files)} SQL file(s) : {[str(f) for f in sql_files]}")
    for sql_file in sql_files:
        print(f"[DBUG] Loading SQL file : {sql_file}")
        try:
            loader = TextLoader(str(sql_file), encoding="utf-8")
            loaded = loader.load()
            print(f"[DBUG] Loaded {len(loaded)} SQL doc(s) from: {sql_file}")
            documents.extend(loaded)
        except Exception as e:
            print(f"[DBUG] Error loading {sql_file.name}: {e}")

    db_files = list(data_path.rglob("**/*.db")) + list(data_path.rglob("**/*.sqlite"))
    print(f"[DBUG] Found {len(db_files)} DB file(s) : {[str(f) for f in db_files]}")
    for db_file in db_files:
        print(f"[DBUG] Loading DB file : {db_file}")
        try:
            db = SQLDatabase.from_uri(f"sqlite:///{db_file}")
            for table in db.get_usable_table_names():
                loader = SQLDatabaseLoader(
                    query=f"SELECT * FROM {table}",
                    db=db,
            )
                loaded = loader.load()
                print(f"[DBUG] Loaded {len(loaded)} row doc(s) from table '{table}' in {db_file.name}")
                documents.extend(loaded)
        except Exception as e:
             print(f"[DBUG] Error loading {db_file.name}: {e}")   
                                 