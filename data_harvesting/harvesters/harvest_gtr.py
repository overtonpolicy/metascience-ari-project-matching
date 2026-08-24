#### UKRI data retrieval code  #####
# Import libraries
import requests_cache
import requests
import json
from datetime import datetime
import time
import pandas as pd
import urllib
import xmltodict
import time


# Get current datetime object
NOW = datetime.now()
# and it's date-only form
TODAY = NOW.strftime("%Y-%m-%d")
print("TODAY: "+TODAY)
# Fixed cutoff used to produce the published GtR dataset. The API results are
# requested newest-first, so harvesting stops once this date is reached.
PROJECT_START_DATE_CUTOFF = datetime(2015, 10, 31)

CACHED_PATH = "data/cache_ukri/http_cache"
requests_cache.install_cache(CACHED_PATH)

def make_request_gtr(url):
    """
    This function makes request and catches the response.
    INPUT: URL

    OUTPUT: response
    """
    session = requests_cache.CachedSession(
        cache_name=CACHED_PATH, expire_after=None)
    try:
        response = session.get(url,headers={"Accept":"application/vnd.rcuk.gtr.xml-v7"}, timeout=20)
    except KeyboardInterrupt:
        exit()    
    except:
        print(response.headers)
        print(response)
        print(f"this request failed: {url}")
        return False

    if response.from_cache != True:
        time.sleep(1) #courtesy delay to avoid flooding the API with requests

    return response

def query_projects_data_using_API():
    """
    Uses UKRI GtR API 2 (see https://gtr.ukri.org/resources/gtrapi2.html) to pull the data. 
    Returns a dataframe containing all the data from the API
    """

    # Start page
    page = 1
    PROJECTS_URL_METADATA = []
    counter = 0
    end_harvest = False

    print('Querying projects (1714 pages+)')
    while True:
        batch_start_time = time.time()
        #Retrieve from the new UKRI API the next page of all projects, sorted by the project start date (sf=pro.sd) descending (so=D)
        url = f"http://gtr.ukri.org/gtr/api/projects?sf=pro.sd&so=D&p={page}&s=100"
        response = make_request_gtr(url)

        if response.status_code == 200:
            if page % 100 == 0:
                print(f'Page: {page}')

            decoded_response = response.content.decode("utf-8")
            response_json = json.loads(json.dumps(xmltodict.parse(decoded_response)))

            number_projects = len(
                response_json['ns2:projects']['ns2:project']
            )

            print(f"Number of projects on page {page} is {number_projects}")

            # Iterate over list of projects
            for index in range(number_projects):
                project = response_json['ns2:projects']['ns2:project'][index]
                # Getting project metadata
                Project_ID = project.get('@ns1:id')
                Project_start_date = None
                Project_end_date = None
                Project_publications = None
                Project_budget = None
                Project_publication_count = 0
                Project_impact_summary = None
                Project_impact_types = None
                Project_impact_sector = None

                for link_index in range(0,len(project['ns1:links']['ns1:link'])) :  # check linked resources and get additional data if present
                    if(project['ns1:links']['ns1:link'][link_index].get("@ns1:rel", None)=="FUND") : # all projects should have a FUND resource
                        Project_start_date = project['ns1:links']['ns1:link'][link_index].get('@ns1:start')
                        Project_start_date_object = datetime.strptime(Project_start_date,"%Y-%m-%dT%H:%M:%SZ") # convert the project starttime to a datetime object so that
                        if(Project_start_date_object<=PROJECT_START_DATE_CUTOFF) :
                            print (f"\n\n***************\nEncountered a project starting on or before {PROJECT_START_DATE_CUTOFF.date()}, so ending run\n*******************\n\n")
                            end_harvest = True # stop harvesting
                            break 
                        else : # if the project is newer than the fixed cutoff, gather its data
                            Project_start_date = project['ns1:links']['ns1:link'][link_index].get("@ns1:start", None)[:10]
                            Project_end_date = project['ns1:links']['ns1:link'][link_index].get("@ns1:end", None)[:10]                              
                            Fund_api_link = project['ns1:links']['ns1:link'][link_index].get("@ns1:href", None)
                            Project_budget = None
                            
                            if(Fund_api_link is not None) :
                                fund_response = False
                                fund_response = make_request_gtr(Fund_api_link)
                                if(fund_response):
                                    fund_decoded_response = fund_response.content.decode("utf-8")
                                    fund_response_json = json.loads(json.dumps(xmltodict.parse(fund_decoded_response)))
                                    Project_budget =  fund_response_json['ns2:fund']['ns2:valuePounds'].get("@ns1:amount", None)                                    

                    if(Project_publication_count==0 and project['ns1:links']['ns1:link'][link_index].get("@ns1:rel", None)=="PUBLICATION") : # when encountering first linked publication, go get the full list from API endpoint            
                        publication_response = False
                        publications_response = make_request_gtr(f'https://gtr.ukri.org/gtr/api/projects/{Project_ID}//outcomes/publications?s=100')

                        if(publications_response):
                            publications_decoded_response = publications_response.content.decode("utf-8")
                            publications_response_json = json.loads(json.dumps(xmltodict.parse(publications_decoded_response)))
                            Project_publication_count = int(publications_response_json['ns2:publications'].get('@ns1:totalSize'))
                            publications=[]
                        
                            if Project_publication_count > 1 : # the publications data in GtR is objects in a list if there's more than one publication
                                for publication in publications_response_json['ns2:publications']['ns2:publication'] :
                                    save_publication = dict()
                                    save_publication['title'] = None if 'ns2:title' not in publication else publication['ns2:title']
                                    save_publication['type'] = None if 'ns2:type' not in publication else publication['ns2:type']
                                    save_publication['date'] = None if 'ns2:datePublished' not in publication else publication['ns2:datePublished'][:10]
                                    save_publication['url'] = None if 'ns2:publicationUrl' not in publication else publication['ns2:publicationUrl']   
                                    save_publication['doi'] = None if 'ns2:doi' not in publication else publication['ns2:doi']                        
                                    publications.append(save_publication)
                            elif Project_publication_count == 1 : # the publications data in GtR is single object if there's only one publication
                                save_publication = dict()
                                save_publication['title'] = None if 'ns2:title' not in publications_response_json['ns2:publications']['ns2:publication'] else publications_response_json['ns2:publications']['ns2:publication']['ns2:title']
                                save_publication['type'] = None if 'ns2:type' not in publications_response_json['ns2:publications']['ns2:publication'] else publications_response_json['ns2:publications']['ns2:publication']['ns2:type']
                                save_publication['date'] = None if 'ns2:datePublished' not in publications_response_json['ns2:publications']['ns2:publication'] else publications_response_json['ns2:publications']['ns2:publication']['ns2:datePublished'][:10]
                                save_publication['url'] = None if 'ns2:publicationUrl' not in publications_response_json['ns2:publications']['ns2:publication'] else publications_response_json['ns2:publications']['ns2:publication']['ns2:publicationUrl']
                                save_publication['doi'] = None if 'ns2:doi' not in publications_response_json['ns2:publications']['ns2:publication'] else publications_response_json['ns2:publications']['ns2:publication']['ns2:doi']                          
                                publications.append(save_publication)

                            Project_publications = json.dumps(publications)                            
                    
                    if(Project_impact_summary is None and project['ns1:links']['ns1:link'][link_index].get("@ns1:rel", None)=="IMPACT_SUMMARY") : # when encountering impact summary, go get it at APi endpoint
                        impactsummary_response = False
                        impactsummary_response = make_request_gtr(project['ns1:links']['ns1:link'][link_index].get("@ns1:href"))

                        if(impactsummary_response):    
                            impactsummary_decoded_response = impactsummary_response.content.decode("utf-8")
                            impactsummary_response_json = json.loads(json.dumps(xmltodict.parse(impactsummary_decoded_response)))
                            Project_impact_summary = impactsummary_response_json['ns2:impactSummary']['ns2:description']
                            if('ns2:impactTypes' in impactsummary_response_json['ns2:impactSummary'] and impactsummary_response_json['ns2:impactSummary']['ns2:impactTypes'] is not None) :
                                for impact_type in impactsummary_response_json['ns2:impactSummary']['ns2:impactTypes'].values() :
                                    if(isinstance(impact_type, list)) :
                                        Project_impact_types = " | ".join(impact_type)
                                    else :
                                        Project_impact_types = impact_type     
                            Project_impact_sector = impactsummary_response_json['ns2:impactSummary']['ns2:sector']
                                 
                if(end_harvest) :
                    break   # propagating breaking, from encountering ending condition above


                #Project_reference = project['ns2:identifiers']['ns2:identifier'].get('#text') #clean_url(urllib.parse.unquote(project["@url"]))
                Project_reference = None if project['ns2:identifiers'] is None else (
                    project['ns2:identifiers']['ns2:identifier'].get('#text')
                    if isinstance(project['ns2:identifiers']['ns2:identifier'], dict) else
                    " | ".join(set([subject.get('#text') for subject in project['ns2:identifiers']['ns2:identifier']]))
                )
                Project_URL = "https://gtr.ukri.org/projects?ref="+Project_reference
                Project_funder = project['ns2:leadFunder'] #project["ns2:fund"]["ns2:funder"]["ns2:name"]
                Project_grant_category = project.get("ns2:grantCategory", None) 
                Project_title = project['ns2:title']
                Project_abstract = project['ns2:abstractText']
                Project_potential_impact = None if 'ns2:potentialImpact' not in project else project['ns2:potentialImpact']
                Project_health_categories = None if project['ns2:healthCategories'] is None else (
                    project['ns2:healthCategories']['ns2:healthCategory']['ns2:text']
                    if isinstance(project['ns2:healthCategories']['ns2:healthCategory'], dict) else
                    " | ".join([subject['ns2:text'] for subject in project['ns2:healthCategories']['ns2:healthCategory']])
                )
                Project_research_categories = None if project['ns2:researchSubjects'] is None else (
                    project['ns2:researchSubjects']['ns2:researchSubject']['ns2:text']
                    if isinstance(project['ns2:researchSubjects']['ns2:researchSubject'], dict) else
                    " | ".join([subject['ns2:text'] for subject in project['ns2:researchSubjects']['ns2:researchSubject']])
                )
                Project_research_topics = None if project['ns2:researchTopics'] is None else (
                    project['ns2:researchTopics']['ns2:researchTopic']['ns2:text']
                    if isinstance(project['ns2:researchTopics']['ns2:researchTopic'], dict) else
                    " | ".join([subject['ns2:text'] for subject in project['ns2:researchTopics']['ns2:researchTopic']])
                )
                Added_on = TODAY
                Added_on_timestamp = datetime.now()

                # Append results to metadata
                project_url_metadata = (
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
                PROJECTS_URL_METADATA.append(project_url_metadata)

            # Adding a new page
            page += 1
            # Resetting counter
            counter = 0

            if(end_harvest) :
                break

        # If counter reach to 3, exit
        elif counter == 3:
            if response.status_code == 500: 
                print(f"Too many status code: {response.status_code}, skipping: {page}")
                page += 1 
                counter +=1 
            else: 
                print(f"Too many status code: {response.status_code}, ended at page: {page}")
                break

        # Counter for status_code != 200
        elif response.status_code != 200:
            print(f"Status code: {response.status_code} for page {page}")
            counter += 1

            # Sleep 20 seconds if status code is not 200
            print ("sleeping 20...")
            time.sleep(20)
        batch_end_time = time.time()
        batch_duration = batch_end_time-batch_start_time
        batches_remaining = (118462/100)-page+1
        hours_remaining = (batch_duration*batches_remaining)/60/60
        minutes_remaining = (batch_duration*batches_remaining)/60
        if(hours_remaining>1.5):
            print (f"\n\nESTIMATING REMAINING TIME TO COMPLETION: {round(hours_remaining)} hours")
        else:
            print (f"\n\nESTIMATING REMAINING TIME TO COMPLETION: {round(minutes_remaining)} minutes")    


    # Metadata columns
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
        'Project_category',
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
    UKRI_df = pd.DataFrame(PROJECTS_URL_METADATA, columns=columns)

    # Fixing Project_URL
    UKRI_df['Project_URL'] = UKRI_df[['Project_reference', 'Project_grant_category']].apply(lambda x: f'http://gtr.ukri.org/projects?ref=studentship-{urllib.parse.quote(x.loc["Project_reference"], safe="")}' if x.loc["Project_grant_category"] == 'Studentship' else f'http://gtr.ukri.org/projects?ref={urllib.parse.quote(x.loc["Project_reference"], safe="")}', axis=1)

    return UKRI_df

ukri_df = query_projects_data_using_API()
len(ukri_df)

ukri_df.columns = ukri_df.columns.str.lower()
ukri_df.head()

assert ukri_df["project_reference"].duplicated().sum() == 0, "duplicates in dataset"

ukri_df.to_parquet("data/GTR_projects_after_2015-10-31.parquet")

df_memory = ukri_df.memory_usage(deep=True).sum()
print(f"DataFrame size in bytes: {df_memory}")
