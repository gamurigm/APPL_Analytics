Massive JS Client
code style: prettier

Welcome to the official JS client library for the Massive REST and WebSocket API. To get started, please see the Getting Started section in our documentation, view the examples directory for code snippets, or the blog post with video tutorials to learn more. To generate the package documentation please run npm run generate-doc.

For upgrade instructions please see the Release Notes.

Note: Polygon.io has rebranded as Massive.com on Oct 30, 2025. Existing API keys, accounts, and integrations continue to work exactly as before. The only change in this SDK is that it now defaults to the new API base at api.massive.com, while api.polygon.io remains supported for an extended period.

For details, see our rebrand announcement blog post or open an issue / contact support@massive.com if you have questions.

Getting the client
To get started, you'll need to install the client library:

npm install --save '@massive.com/client-js'
Next, create a new client with your API key.

import { restClient } from '@massive.com/client-js';
const rest = restClient(process.env.POLY_API_KEY);
Using the client
After creating the client, making calls to the Massive API is easy. For example, here's how to get aggregates (bars):

rest.getStocksAggregates("AAPL", 1, GetStocksAggregatesTimespanEnum.Day, "2023-01-01", "2023-04-14").then((response) => {
	console.log(response);
}).catch(e => {
	console.error('An error happened:', e);
});
Or, maybe you want to get the last trades or quotes for a ticker:

// last trade
rest.getLastStocksTrade("AAPL").then((response) => {
	console.log(response);
}).catch(e => {
	console.error('An error happened:', e);
});

// last quote (NBBO)
rest.getLastStocksQuote("AAPL").then((response) => {
	console.log(response);
}).catch(e => {
	console.error('An error happened:', e);
});
Finally, maybe you want a market-wide snapshot of all tickers:

rest.getSnapshots().then((response) => {
	console.log(response);
}).catch(e => {
	console.error('An error happened:', e);
});
See full examples for more details on how to use this client effectively.

Pagination
The client can handle pagination for you through the globalFetchOptions by turning on the pagination: true option. The feature will automatically fetch all next_url pages of data when the API response indicates more data is available.

import { restClient } from '@massive.com/client-js';

const globalFetchOptions = {
	pagination: true,
};
const rest = restClient(process.env.POLY_API_KEY, "https://api.massive.com", globalFetchOptions);

rest.getStocksAggregates("AAPL", 1, GetStocksAggregatesTimespanEnum.Day, "2023-01-01", "2023-04-14").then((response) => {
	const data = response.data; // convert axios-wrapped response
	const resultCount = data.resultsCount;
	console.log("Result count:", resultCount);
}).catch(e => {
	console.error('An error happened:', e);
});
If there is a next_url field in the API response, the client will recursively fetch the next page for you, and then pass along the accumulated data.

WebSocket Client
Import the Websocket client and models packages to get started. You can get preauthenticated websocket clients for the 3 topics.

import { websocketClient } from "@massive.com/client-js";
const stocksWS = websocketClient(process.env.POLY_API_KEY, 'wss://delayed.massive.com').stocks();

stocksWS.onmessage = ({response}) => {
  const [message] = JSON.parse(response);

  stocksWS.send('{"action":"subscribe", "params":"AM.MSFT,A.MSFT"}');

  switch (message.ev) {
    case "AM":
      // your trade message handler
      break;
    case "A":
      // your trade message handler
      break;
  }
};

stocksWS.send({ action: "subscribe", params: "T.MSFT" });
See full examples for more details on how to use this client effectively.

Contributing
If you found a bug or have an idea for a new feature, please first discuss it with us by submitting a new issue. We will respond to issues within at most 3 weeks. We're also open to volunteers if you want to submit a PR for any open issues but please discuss it with us beforehand. PRs that aren't linked to an existing issue or discussed with us ahead of time will generally be declined. If you have more general feedback or want to discuss using this client with other users, feel free to reach out on our Slack channel.

About
The official JS client library for the Massive.com REST and WebSocket API.

massive.com/
Topics
javascript library js websocket lib api-client polygon polygonio
Resources
 Readme
License
 MIT license
 Activity
 Custom properties
Stars
 244 stars
Watchers
 11 watching
Forks
 72 forks
Report repository
Releases 40
v8.2.0
Latest
on Aug 14
+ 39 releases
Packages
No packages published
Used by 571
@TanmayKhandelwalX
@drobati
@kenchengkc
@MaikolReyes
@letehaha
@s4nj1th
@arthurra
@AnthonyVo1987
+ 563
Contributors
30
@bassochette
@teambailey
@timetraveler328
@mpatel18
@justinpolygon
@penelopus
@tharnach
@Stormy110
@dependabot[bot]
@hsynlms
@randomf
@HunterL
@jaydenwindle
@yehudabortz
+ 16 contributors
Deployments
Languages
TypeScript
97.7%
 
Mustache
1.3%
 
Other
1.0%
Footer
© 2025 GitHub, Inc.
Footer navigation
Terms
Privacy
Security
Status