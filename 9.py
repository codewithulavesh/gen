# pip install wikipedia pydantic

import wikipedia
import re
from pydantic import BaseModel
from typing import Optional

class InstitutionInfo(BaseModel):
    name: str
    founder: Optional[str] = None
    founding_date: Optional[str] = None
    branches: Optional[int] = None
    employees: Optional[int] = None
    summary: str

def get_info(name):
    page = wikipedia.page(name, auto_suggest=False)
    text = page.content

    founder_match = re.search(r"founded by ([A-Za-z .]+)", text, re.I)
    date_match = re.search(r"(18|19|20)\d{2}", text)
    branch_match = re.search(r"(\d[\d,]*) branches", text, re.I)
    employee_match = re.search(r"(\d[\d,]*) employees", text, re.I)

    return InstitutionInfo(
        name=name,
        founder=founder_match.group(1).strip() if founder_match else None,
        founding_date=date_match.group(0) if date_match else None,
        branches=int(branch_match.group(1).replace(",", "")) if branch_match else None,
        employees=int(employee_match.group(1).replace(",", "")) if employee_match else None,
        summary=wikipedia.summary(name, sentences=4)
    )

try:
    institution = input("Enter Institution Name: ")
    result = get_info(institution)
    print(result.model_dump_json(indent=2))
except Exception as e:
    print("Error:", e)
