import os
from bs4 import BeautifulSoup
from sec_edgar_downloader import Downloader

def fetch_and_extract_contracts(ticker, output_dir="sec_data"):
    os.makedirs(output_dir, exist_ok=True)
    
    dl = Downloader(company_name="ContractEngine_Research", email_address="sanjayp0412005@gmail.com", download_folder=output_dir)
    
    print(f"Fetching recent filings for {ticker}...")
    dl.get("10-K", ticker, limit=5, download_details=True)
    dl.get("8-K", ticker, limit=10, download_details=True)
    
    contract_count = 0
    for root, dirs, files in os.walk(output_dir):
        for file in files:
            # Strictly target only text and html files to avoid binary garbage
            if file.endswith((".txt", ".htm", ".html")):
                file_path = os.path.join(root, file)
                
                try:
                    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                        content = f.read()
                except Exception:
                    continue
                    
                if "EX-10" in content or "EXHIBIT 10" in content.upper():
                    soup = BeautifulSoup(content, "lxml")
                    clean_text = soup.get_text(separator="\n", strip=True)
                    
                    save_path = os.path.join(output_dir, f"{ticker}_contract_{contract_count}.txt")
                    with open(save_path, "w", encoding="utf-8") as out_file:
                        out_file.write(clean_text)
                        
                    contract_count += 1
                    
    print(f"Extraction complete. Found {contract_count} potential material contracts for {ticker}.")

if __name__ == "__main__":
    target_companies = ["AAPL", "MSFT", "TSLA"]
    for company in target_companies:
        fetch_and_extract_contracts(company)