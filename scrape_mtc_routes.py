"""
MTC Bus Route Dataset Scraper
Scrapes all bus routes from https://mtcbus.tn.gov.in/Home/routewiseinfo
and saves them to CSV and JSON.
"""

import json
import sys
import time
import warnings

warnings.filterwarnings('ignore')

import pandas as pd
import requests
from bs4 import BeautifulSoup

BASE_URL = "https://mtcbus.tn.gov.in/Home/routewiseinfo"
OUTPUT_CSV  = "mtc_bus_routes.csv"
OUTPUT_JSON = "mtc_bus_routes.json"
DELAY_BETWEEN_REQUESTS = 0.5   # seconds — be polite to the server


def get_fresh_session_and_routes():
    """Open a new session, grab the CSRF token, and return the full route list."""
    session = requests.Session()
    session.headers.update({
        'User-Agent':      'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
        'Accept':          'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
        'Accept-Language': 'en-US,en;q=0.5',
        'Referer':         'https://mtcbus.tn.gov.in/Home/routewiseinfo',
    })

    resp = session.get(BASE_URL, verify=False)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, 'html.parser')

    csrf_input = soup.find('input', {'name': 'csrf_test_name'})
    csrf_token = csrf_input.get('value') if csrf_input else None

    select = soup.find('select', {'name': 'selroute'})
    routes = []
    if select:
        for opt in select.find_all('option'):
            val  = opt.get('value', '').strip()
            text = opt.text.strip()
            if val and text != '--Route--':
                routes.append(val)

    return session, csrf_token, routes


def get_csrf_token(session):
    """Refresh the CSRF token from the page (call every ~50 routes)."""
    resp = session.get(BASE_URL, verify=False)
    resp.raise_for_status()
    soup  = BeautifulSoup(resp.text, 'html.parser')
    token = soup.find('input', {'name': 'csrf_test_name'})
    return token.get('value') if token else None


def scrape_route(session, csrf_token, route_value):
    """Scrape one route and return its data dict plus an updated CSRF token."""
    resp = session.get(BASE_URL, params={
        'csrf_test_name': csrf_token,
        'selroute':       route_value,
        'submit':         ''
    }, verify=False)
    resp.raise_for_status()

    soup = BeautifulSoup(resp.text, 'html.parser')

    # Grab the refreshed token for the next call
    csrf_input = soup.find('input', {'name': 'csrf_test_name'})
    new_csrf   = csrf_input.get('value') if csrf_input else None

    route_no = origin = destination = ""
    for div in soup.find_all('div', class_='type'):
        label_span = div.find('span')
        value_h5   = div.find('h5')
        if label_span and value_h5:
            label = label_span.text.strip()
            value = value_h5.text.strip()
            if 'Route No'   in label: route_no    = value
            elif 'Origin'   in label: origin      = value
            elif 'Destination' in label: destination = value

    stages = []
    route_ul = soup.find('ul', class_='route')
    if route_ul:
        for li in route_ul.find_all('li'):
            stage_span = li.find('span')
            stage_num  = stage_span.text.strip() if stage_span else ""
            stage_name = li.text.strip()
            if stage_num:
                stage_name = stage_name.replace(stage_num, '', 1).strip()
            stages.append({
                'stage_number': int(stage_num) if stage_num.isdigit() else stage_num,
                'stage_name':   stage_name
            })

    return {
        'route_no':    route_no,
        'origin':      origin,
        'destination': destination,
        'num_stages':  len(stages),
        'stages':      stages
    }, new_csrf


def main():
    print("=" * 70)
    print("  MTC Bus Route Dataset Scraper")
    print("  Source: https://mtcbus.tn.gov.in/Home/routewiseinfo")
    print("=" * 70)

    print("\n[1/3] Fetching route list...")
    session, csrf_token, routes = get_fresh_session_and_routes()
    total_routes = len(routes)
    print("  Found {} routes to scrape".format(total_routes))
    print("  CSRF Token: {}...".format(csrf_token[:20] if csrf_token else "NONE"))

    if total_routes == 0:
        print("ERROR: No routes found. The website structure may have changed.")
        sys.exit(1)

    est_mins = total_routes * (DELAY_BETWEEN_REQUESTS + 0.5) / 60
    print("\n[2/3] Scraping {} routes (est. ~{:.0f} min)...".format(total_routes, est_mins))

    all_routes_data    = []   # full nested JSON
    all_routes_flat    = []   # one row per stage (for detailed CSV)
    all_routes_summary = []   # one row per route (for summary CSV)
    failed_routes      = []
    current_csrf       = csrf_token

    for idx, route_val in enumerate(routes):
        tag = "[{}/{}]".format(idx + 1, total_routes)

        try:
            route_data, new_csrf = scrape_route(session, current_csrf, route_val)
            if new_csrf:
                current_csrf = new_csrf

            if route_data['route_no']:
                all_routes_data.append(route_data)

                stage_names = [s['stage_name'] for s in route_data['stages']]
                all_routes_summary.append({
                    'route_no':    route_data['route_no'],
                    'origin':      route_data['origin'],
                    'destination': route_data['destination'],
                    'num_stages':  route_data['num_stages'],
                    'stages':      ' -> '.join(stage_names)
                })
                for stage in route_data['stages']:
                    all_routes_flat.append({
                        'route_no':    route_data['route_no'],
                        'origin':      route_data['origin'],
                        'destination': route_data['destination'],
                        'stage_number': stage['stage_number'],
                        'stage_name':  stage['stage_name']
                    })

                print("  {} Route {}: {} → {} ({} stages)".format(
                    tag, route_data['route_no'],
                    route_data['origin'], route_data['destination'],
                    route_data['num_stages']))
            else:
                print("  {} Route '{}': No data returned".format(tag, route_val))
                failed_routes.append(route_val)

        except Exception as e:
            print("  {} Route '{}': ERROR - {}".format(tag, route_val, e))
            failed_routes.append(route_val)
            try:
                current_csrf = get_csrf_token(session)
            except:
                session, current_csrf, _ = get_fresh_session_and_routes()

        time.sleep(DELAY_BETWEEN_REQUESTS)

        # Refresh CSRF every 50 routes to avoid token expiry
        if (idx + 1) % 50 == 0 and (idx + 1) < total_routes:
            print("  ... Refreshing session (processed {}/{})...".format(idx + 1, total_routes))
            try:
                current_csrf = get_csrf_token(session)
            except:
                session, current_csrf, _ = get_fresh_session_and_routes()

    print("\n[3/3] Saving results...")

    with open(OUTPUT_JSON, 'w', encoding='utf-8') as f:
        json.dump(all_routes_data, f, indent=2, ensure_ascii=False)
    print("  ✓ JSON : {} ({} routes)".format(OUTPUT_JSON, len(all_routes_data)))

    if all_routes_summary:
        pd.DataFrame(all_routes_summary).to_csv(
            "mtc_bus_routes_summary.csv", index=False, encoding='utf-8-sig')
        print("  ✓ CSV  : mtc_bus_routes_summary.csv ({} routes)".format(len(all_routes_summary)))

    if all_routes_flat:
        pd.DataFrame(all_routes_flat).to_csv(OUTPUT_CSV, index=False, encoding='utf-8-sig')
        print("  ✓ CSV  : {} ({} stage entries)".format(OUTPUT_CSV, len(all_routes_flat)))

    print("\n" + "=" * 70)
    print("  SCRAPING COMPLETE")
    print("  Routes scraped : {}/{}".format(len(all_routes_data), total_routes))
    if failed_routes:
        print("  Failed ({})    : {}{}".format(
            len(failed_routes),
            ', '.join(failed_routes[:20]),
            '...' if len(failed_routes) > 20 else ''))
    print("  Stage entries  : {}".format(len(all_routes_flat)))
    print("=" * 70)


if __name__ == '__main__':
    main()
