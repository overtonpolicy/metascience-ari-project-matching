#### Horizons funding data retrieval code by Janne-Tuomas Seppänen #####
# Import libraries
import requests_cache
import requests
import json
from datetime import timedelta, datetime
import time
import pandas as pd
import urllib
import xmltodict
import time
import zipfile
from pprint import pprint
import os
import codecs


# Get current datetime object
NOW = datetime.now()
# and it's date-only form
TODAY = NOW.strftime("%Y-%m-%d")
print("TODAY: "+TODAY)

CACHED_PATH = "data/cache_horizoneurope/http_cache" #cache in a separate folder
requests_cache.install_cache(CACHED_PATH)

def make_request_dataeuropa(url):
    """
    This function makes request and catches the response.
    INPUT: URL

    OUTPUT: response
    """
    session = requests_cache.CachedSession(
        cache_name=CACHED_PATH, expire_after=None)
    try:
        response = session.get(url, timeout=60)
        response.raise_for_status()
    except KeyboardInterrupt:
        exit()    
    except requests.exceptions.RequestException as e:
        print(e)
        print(f"this request failed: {url}")
        time.sleep(60)  # wait for 60 seconds before next one
        return False

    if response.from_cache != True:
        time.sleep(1) #courtesy delay to avoid flooding the API with requests

    return response

def query_projects_zip_files():
    # check whether the unzipped files exist in cache_horizon/projects folder
    if not os.path.exists("data/cache_horizoneurope/projects/project.json") or not os.path.exists("data/cache_horizoneurope/projects/euroSciVoc.json"): #if they do not exist, proceed to download and unzip
        #create if not exits the folder data/cache_horizoneurope/projects
        os.makedirs("data/cache_horizoneurope/projects", exist_ok=True)
        print("\ndownloading zip files...")
        projects_zip = make_request_dataeuropa("https://cordis.europa.eu/data/cordis-HORIZONprojects-json.zip")
        # Save the zip data into a file
        if projects_zip and projects_zip.status_code == 200:

            with open("data/cache_horizoneurope/projects_zip", "wb") as f:
                print("\nSaving projects zip file...")
                f.write(projects_zip.content)
                print("\nExtracting projects zip file...")
                # Extract only the project.json file
                zipfile.ZipFile("data/cache_horizoneurope/projects_zip","r").extract(member="project.json", path="data/cache_horizoneurope/projects")
                # Extract only the euroSciVoc.json file
                zipfile.ZipFile("data/cache_horizoneurope/projects_zip","r").extract(member="euroSciVoc.json", path="data/cache_horizoneurope/projects")
        else:
            print("Failed to download projects zip file.")
    else:
        print("\ngetting json files from cache...")
    # parse the project.json file into json object
    projects_json = json.load(codecs.open("data/cache_horizoneurope/projects/project.json", "r", "utf-8-sig"))
    euroSciVoc_json = json.load(codecs.open("data/cache_horizoneurope/projects/euroSciVoc.json", "r", "utf-8-sig"))
    #convert euroSciVoc_json into a dict mapping from ProjectID to all EuroSciVocTitles of that ProjectID
    euroSciVoc_dict = {}
    for item in euroSciVoc_json:
        project_id = item['projectID']
        title = item['euroSciVocTitle']
        if project_id not in euroSciVoc_dict:
            euroSciVoc_dict[project_id] = []
        euroSciVoc_dict[project_id].append(title)

    # check whether the unzipped file exists in cache_horizoneurope/publications folder
    if not os.path.exists("data/cache_horizoneurope/publications/projectPublications.json"): #if it doesnt exist, proceed to download and unzip
        #create if not exits the folder data/cache_horizoneurope/publications
        os.makedirs("data/cache_horizoneurope/publications", exist_ok=True)
        publications_zip = make_request_dataeuropa("https://cordis.europa.eu/data/cordis-HORIZONprojectPublications-json.zip")
        # Save the zip data into a file
        if publications_zip and publications_zip.status_code == 200:
            with open("data/cache_horizoneurope/publications_zip", "wb") as f:
                f.write(publications_zip.content)
                print("\nExtracting publications zip file...")
                #Extract only the projectPublications.json file
                zipfile.ZipFile("data/cache_horizoneurope/publications_zip","r").extract(member="projectPublications.json", path="data/cache_horizoneurope/publications")
        else:
            print("Failed to download publications zip file.")
    #parse the projectPublications.json file into json object        
    publications_json = json.load(codecs.open("data/cache_horizoneurope/publications/projectPublications.json", "r", "utf-8-sig"))


    # check whether the unzipped file exists in cache_horizoneurope/reports folder
    if not os.path.exists("data/cache_horizoneurope/reports/reportSummaries.json"): #if it doesnt exist, proceed to download and unzip
        #create if not exits the folder data/cache_horizoneurope/reports
        os.makedirs("data/cache_horizoneurope/reports", exist_ok=True)
        reports_zip = make_request_dataeuropa("https://cordis.europa.eu/data/cordis-HORIZONreports-json.zip")
        # Save the zip data into a file
        if reports_zip and reports_zip.status_code == 200:
            with open("data/cache_horizoneurope/reports_zip", "wb") as f:
                f.write(reports_zip.content)
            print("\nExtracting reports zip file...")
            #Extract only the reportSummaries.json file
            zipfile.ZipFile("data/cache_horizoneurope/reports_zip","r").extract(member="reportSummaries.json", path="data/cache_horizoneurope/reports")
        else:
            print("Failed to download reports zip file.")
    #parse the reportSummaries.json file into json object
    reports_json = json.load(codecs.open("data/cache_horizoneurope/reports/reportSummaries.json", "r", "utf-8-sig"))

    # download all xmls as zip and extract them locally, so that we can then get them directly from cache instead of having to make requests for each xml separately.
    # check whether the unzipped file exists in cache_horizoneurope/reports folder or if the folder is empty
    if not os.path.exists("data/cache_horizoneurope/reports/reports_xml") or not os.listdir("data/cache_horizoneurope/reports/reports_xml"):
        #create if not exits the folder data/cache_horizoneurope/reports/reports_xml
        os.makedirs("data/cache_horizoneurope/reports/reports_xml", exist_ok=True)        
        #if the zip file doesnt exist, proceed to download and unzip
        if not os.path.exists("data/cache_horizoneurope/reports/reports_xml_zip"):
            reports_xml_zip_request = make_request_dataeuropa("https://cordis.europa.eu/data/cordis-HORIZONreports-xml.zip")
            # Save the zip data into a file
            if reports_xml_zip_request and reports_xml_zip_request.status_code == 200:
                with open("data/cache_horizoneurope/reports/reports_xml_zip", "wb") as f:
                    f.write(reports_xml_zip_request.content)
            else:
                print("Failed to download reportsxml zip files.")
        else:
            print("\nReports xml zip file already exists in cache.")
        # Now extract the zip file if it exists and the reports_xml folder is empty
        if os.path.exists("data/cache_horizoneurope/reports/reports_xml_zip"):
            if not os.listdir("data/cache_horizoneurope/reports/reports_xml"):
                print("\nExtracting reports xml zip files...")
                #Extract all files
                zipfile.ZipFile("data/cache_horizoneurope/reports/reports_xml_zip","r").extractall(path="data/cache_horizoneurope/reports/reports_xml")
            else:
                print("\nReports xml files already extracted in cache.")
        else:
            print("Reports xml zip file does not exist, cannot extract xml files.")        
    else:
        print("\nReports xml files already exist in cache.")

    return {"projects_json": projects_json, "publications_json": publications_json, "reports_json": reports_json, "euroSciVoc_dict": euroSciVoc_dict}

def query_reports_xml_files(reports_json):
    #begin processing reports for each project
    number_of_items = len(reports_json)
    skipped_count = 0
    print(f"\nBegin processing {number_of_items} projects")

    # for each report in reports_json, get the report summary XML * from cache * and parse it
    reportcount = 0
    starttime = time.time()
    for report in reports_json:     
        #get the projectID as string
        projectID = str(report.get("projectID"))
        # if summary for this projectID already exists in summary_map, skip it
        if (projectID in summary_map.keys()):
            #print(f"Skipping report summary for projectID {projectID} as it already exists in cache...")
            skipped_count += 1
            continue
        else:
            #print(f"Processing report summary for projectID {projectID}...")
            rcn = report.get("rcn")
            #get the report summary xml from cache_horizoneurope/reports/reports_xml/result-rcn-<rcn>_en.xml
            report_xml_path = f"data/cache_horizoneurope/reports/reports_xml/result-rcn-{rcn}_en.xml"
            report_summary_xml = open(report_xml_path, "r", encoding="utf-8")
            if report_summary_xml:
                report_summary_dict = xmltodict.parse(report_summary_xml.read())
                report_summary_json = json.loads(json.dumps(report_summary_dict))
                summary_text = None if 'summary' not in report_summary_json['result'] else report_summary_json['result']['summary']
                work_performed_text = None if 'workPerformed' not in report_summary_json['result'] else report_summary_json['result']['workPerformed']
                final_results_text = None if 'finalResults' not in report_summary_json['result'] else report_summary_json['result']['finalResults']
                report_summary_texts = {report['projectID']:{'projectID': report['projectID'], 'summary': summary_text, 'workPerformed': work_performed_text, 'finalResults': final_results_text}}
            else:
                report_summary_texts = {report['projectID']:{'projectID': report['projectID'], 'summary': f"error: trying to get https://cordis.europa.eu/result/rcn/{rcn}/en?format=xml failed", 'workPerformed': None, 'finalResults': None}}

            #add the report_summary_texts to summary_map
            summary_map.update(report_summary_texts)

            #On every 100th new report, cache results so far to a file, so we can skip them in future runs, and show estimated remaining time
            if reportcount % 100 == 0 and reportcount > 0:
                with open("data/cache_horizoneurope/reports/report_summaries_texts_cache.json", "w", encoding="utf-8") as f:
                    json.dump(summary_map, f, ensure_ascii=False, indent=4)
                    print(f"Skipped {skipped_count}, cached at report count {reportcount}...")
                duration_now = time.time() - starttime
                avg_time_per_report = duration_now / reportcount
                remaining_time = (number_of_items - (reportcount+skipped_count)) * avg_time_per_report
                print(f"Projects remaining: {number_of_items - (reportcount+skipped_count)}. Estimated remaining time: {remaining_time/60:.2f} minutes.")

            #after processing 30 new reports, pause for debugging purposes
            #if reportcount == 30:
            #    print("\nPausing after 30 new reports for debugging purposes...")
            #    break

            reportcount+=1

    endtime = time.time()
    total_duration_minutes = (endtime - starttime) / 60
    print(f"Processed {reportcount+skipped_count} of {number_of_items} projects in {total_duration_minutes:.2f} minutes.")
    return True

# Main code execution starts here
# First, download and extract the zip files, and parse into jsons if not already done

json_responses = query_projects_zip_files() 

# get the reports_json from the json_responses
reports_json = json_responses.get("reports_json")

# read the report_summaries_texts_cache.json if it exists
if os.path.exists("data/cache_horizoneurope/reports/report_summaries_texts_cache.json"):
    with open("data/cache_horizoneurope/reports/report_summaries_texts_cache.json", "r", encoding="utf-8") as f:
        summary_map = json.load(f)
    print("\nLoaded cached report summaries...")
else: # else initialize the summary_map as empty dict
    summary_map = {}

# download each report summary XML and parse texts from it and add to summary_map, if the projectID is not already in summary_map
query_reports_xml_files(reports_json) 

#save the final summary_map to report_summaries_texts_cache.json
with open("data/cache_horizoneurope/reports/report_summaries_texts_cache.json", "w", encoding="utf-8") as f:
    json.dump(summary_map, f, ensure_ascii=False, indent=4)
    print("\nSaved final report summaries...")

# assemble data into a single dataframe for saving as parquet file
PROJECTS_METADATA = []
projects_json = json_responses.get("projects_json")
publications_json = json_responses.get("publications_json")
euroSciVoc_json = json_responses.get("euroSciVoc_dict")

# for each project in projects_json, get its publications and report summaries from summary_map, and assemble into a single dict
counter = 0
print("\nAssembling project metadata into dataframe...")
for project in projects_json:
    counter += 1
    Project_ID = project.get("id", None)

    project_publications = [pub for pub in publications_json if pub.get("projectID") == Project_ID]
    project_report_summary = summary_map.get(str(Project_ID), {})

    project_euroSciVocs = euroSciVoc_json.get(Project_ID, [])
    # Now assemble all metadata fields into variables
    # following the metadata schema we use for UKRI data even though not all fields are applicable
    
    Project_URL = f"https://cordis.europa.eu/project/id/{Project_ID}"
    Project_reference = Project_ID
    Project_publication_count = len(project_publications)
    #parse publication metadata into {"title": <title>, "type": <type>, "date": <date>, "url": <url>, "doi": <doi>}
    Project_publications = []
    
    for pub in project_publications:
        pub_metadata = {
            "title": pub.get("title", None),
            "type": pub.get("isPublishedAs", None),
            "date": pub.get("publishedYear", None),
            "url": pub.get("url", None),
            "doi": pub.get("doi", None),
            "isbn": pub.get("isbn", None)
        }
        #convert pub_metadata to json string for easier storage in dataframe
        Project_publications.append(pub_metadata)

    Project_publications = json.dumps(Project_publications, ensure_ascii=False)
    Project_impact_summary = json.dumps(project_report_summary, ensure_ascii=False)
    Project_impact_types = None
    Project_impact_sector = None
    Project_funder ="HorizonEurope: "+project.get("fundingScheme", None)
    Project_grant_category = None
    Project_start_date = project.get("startDate", None)
    Project_end_date = project.get("endDate", None)
    Project_budget = round(float(project.get("ecMaxContribution", "0")))
    Project_title = project.get("title", None)
    Project_abstract = project.get("objective", None)
    Project_health_categories = None
    Project_research_categories = None
    Project_research_topics = " | ".join(project_euroSciVocs)
    Added_on = TODAY
    Added_on_timestamp = NOW.strftime("%Y-%m-%d %H:%M:%S")

    # Append results to metadata
    project_metadata = (
        Project_ID,
        Project_URL,
        Project_reference,
        Project_publication_count,
        Project_publications,
        Project_impact_summary,
        Project_impact_types,
        Project_impact_sector,
        Project_funder,
        Project_grant_category,
        Project_start_date,
        Project_end_date,
        Project_budget,
        Project_title,
        Project_abstract,
        Project_health_categories,
        Project_research_categories,
        Project_research_topics,
        Added_on,
        Added_on_timestamp
        )
    
    PROJECTS_METADATA.append(project_metadata)
    if(counter % 1000 == 0):
        print(f"Assembled metadata for {counter} projects...")
  

 # Metadata columns matching with project_metadata tuple
columns = [         
    'Project_ID',
    'Project_URL',
    'Project_reference',
    'Project_publication_count',
    'Project_publications',
    'Project_impact_summary',
    'Project_impact_types',
    'Project_impact_sector',
    'Project_funder',
    'Project_grant_category',
    'Project_start_date',
    'Project_end_date',
    'Project_budget',
    'Project_title',
    'Project_abstract',
    'Project_health_categories',
    'Project_research_categories',
    'Project_research_topics',
    'Added_on',
    'Added_on_timestamp'
    ]

# Constructing a dataframe
HEurope_df = pd.DataFrame(PROJECTS_METADATA, columns=columns)

HEurope_df.columns = HEurope_df.columns.str.lower()
HEurope_df.head()

# Save the dataframe as parquet file
HEurope_df.to_parquet(f"data/HorizonEurope_projects.parquet")

df_memory = HEurope_df.memory_usage(deep=True).sum()
print(f"DataFrame size in bytes: {df_memory}")

print("\nHorizonEurope data harvesting completed!")
print("\n\n")
