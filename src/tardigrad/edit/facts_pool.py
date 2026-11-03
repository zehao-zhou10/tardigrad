"""Original closed-book recall items for the edit track.

Each line is question, gold answer, and three distractors, separated by
pipes. This is not an official benchmark test split. ``facts.py`` cuts the
pool into train, search, and validation.
"""

from __future__ import annotations

_ROWS = """
What is the capital of France?|Paris|Lyon|Nice|Marseille
What is the capital of Japan?|Tokyo|Osaka|Kyoto|Nagoya
What is the capital of Italy?|Rome|Milan|Naples|Turin
What is the capital of Spain?|Madrid|Barcelona|Seville|Valencia
What is the capital of Germany?|Berlin|Munich|Hamburg|Frankfurt
What is the capital of the United Kingdom?|London|Manchester|Edinburgh|Birmingham
What is the capital of Canada?|Ottawa|Toronto|Vancouver|Montreal
What is the capital of Australia?|Canberra|Sydney|Melbourne|Perth
What is the capital of Brazil?|Brasilia|Rio de Janeiro|Sao Paulo|Salvador
What is the capital of Egypt?|Cairo|Alexandria|Giza|Luxor
What is the capital of India?|New Delhi|Mumbai|Kolkata|Chennai
What is the capital of China?|Beijing|Shanghai|Guangzhou|Shenzhen
What is the capital of Mexico?|Mexico City|Guadalajara|Monterrey|Cancun
What is the capital of Russia?|Moscow|Saint Petersburg|Kazan|Novosibirsk
What is the capital of Kenya?|Nairobi|Mombasa|Kisumu|Nakuru
What is the capital of Argentina?|Buenos Aires|Cordoba|Rosario|Mendoza
What is the capital of Norway?|Oslo|Bergen|Trondheim|Stavanger
What is the capital of Greece?|Athens|Thessaloniki|Patras|Heraklion
What is the capital of Portugal?|Lisbon|Porto|Coimbra|Faro
What is the capital of Thailand?|Bangkok|Chiang Mai|Phuket|Pattaya
What is the capital of Sweden?|Stockholm|Gothenburg|Malmo|Uppsala
What is the capital of Poland?|Warsaw|Krakow|Gdansk|Wroclaw
What is the capital of Turkey?|Ankara|Istanbul|Izmir|Antalya
What is the capital of South Korea?|Seoul|Busan|Incheon|Daegu
What is the capital of New Zealand?|Wellington|Auckland|Christchurch|Hamilton
What is the capital of Ireland?|Dublin|Cork|Galway|Limerick
What is the capital of Switzerland?|Bern|Zurich|Geneva|Basel
What is the capital of Austria?|Vienna|Salzburg|Innsbruck|Graz
What is the capital of the Netherlands?|Amsterdam|Rotterdam|The Hague|Utrecht
What is the capital of Belgium?|Brussels|Antwerp|Ghent|Bruges
Which continent is Egypt on?|Africa|Asia|Europe|South America
Which continent is Brazil on?|South America|Africa|Europe|Asia
Which continent is Japan on?|Asia|Europe|Africa|North America
Which continent is Spain on?|Europe|Africa|Asia|South America
Which ocean lies east of the United States?|Atlantic|Pacific|Indian|Arctic
Which ocean lies west of California?|Pacific|Atlantic|Indian|Southern
Which ocean is the largest?|Pacific|Atlantic|Indian|Arctic
Which river is the longest in Africa?|Nile|Amazon|Congo|Niger
Which river is the longest in South America?|Amazon|Nile|Mississippi|Danube
What is the highest mountain on Earth?|Mount Everest|K2|Kilimanjaro|Mont Blanc
Mount Kilimanjaro is in which country?|Tanzania|Kenya|Ethiopia|Uganda
The Sahara Desert is on which continent?|Africa|Asia|Australia|South America
The Great Barrier Reef is off the coast of which country?|Australia|Brazil|Mexico|Iceland
Which country is also a continent?|Australia|India|Spain|Japan
Which sea lies between Europe and Africa?|Mediterranean|Caribbean|Baltic|Caspian
The Panama Canal is in which country?|Panama|Egypt|Mexico|Colombia
The Suez Canal is in which country?|Egypt|Panama|Greece|Morocco
Which US state is made of islands?|Hawaii|Alaska|Florida|Texas
Which is the smallest US state by area?|Rhode Island|Delaware|Connecticut|Vermont
Which is the largest US state by area?|Alaska|Texas|California|Montana
Which direction does the Nile flow?|north|south|east|west
The Amazon rainforest is mostly in which country?|Brazil|Peru|Colombia|Venezuela
Which mountain range contains Mount Everest?|Himalayas|Andes|Alps|Rockies
Which desert is in Mongolia and China?|Gobi|Sahara|Kalahari|Mojave
Lake Superior is one of which group of lakes?|Great Lakes|Finger Lakes|Rift Lakes|Alpine Lakes
Which strait separates Europe from Africa at the Mediterranean?|Strait of Gibraltar|Bering Strait|Bosporus|Malacca Strait
Vatican City is surrounded by which city?|Rome|Paris|Madrid|Athens
Which country has the city of Machu Picchu?|Peru|Chile|Mexico|Bolivia
The island of Honshu is part of which country?|Japan|China|Indonesia|Philippines
Which language is the primary language of Brazil?|Portuguese|Spanish|French|Italian
Which language is the primary language of Egypt?|Arabic|Persian|Turkish|Hebrew
Which language is the primary language of Japan?|Japanese|Chinese|Korean|Thai
Which language is the primary language of Mexico?|Spanish|Portuguese|English|French
Which language is the primary language of France?|French|Spanish|Italian|German
Which currency is used in Japan?|yen|won|yuan|dollar
Which currency is used in the United Kingdom?|pound|euro|dollar|franc
Which currency is used in France?|euro|franc|pound|dollar
Which currency is used in the United States?|dollar|euro|pound|peso
Which currency is used in Mexico?|peso|dollar|real|euro
Which currency is used in India?|rupee|rupiah|ringgit|rand
What is the chemical symbol for gold?|Au|Ag|Fe|Cu
What is the chemical symbol for silver?|Ag|Au|Si|Sn
What is the chemical symbol for iron?|Fe|Ir|In|F
What is the chemical symbol for sodium?|Na|S|So|N
What is the chemical symbol for potassium?|K|P|Po|Pt
What is the chemical symbol for oxygen?|O|Ox|Og|Os
What is the chemical symbol for carbon?|C|Ca|Co|Cr
What is the chemical symbol for helium?|He|H|Hm|Hl
What is the chemical symbol for nitrogen?|N|Ni|Ne|Na
What is the chemical symbol for calcium?|Ca|C|Cl|Cu
What is the atomic number of hydrogen?|1|2|6|8
What is the atomic number of carbon?|6|8|12|14
What is the atomic number of oxygen?|8|6|16|10
Water is also known by which chemical formula?|H2O|CO2|NaCl|O2
Table salt is which compound?|sodium chloride|sodium carbonate|potassium iodide|calcium sulfate
Carbon dioxide has which chemical formula?|CO2|CO|C2O|O2
The pH of pure water is about which number?|7|1|0|14
Diamond is a form of which element?|carbon|silicon|calcium|iron
Which gas do plants release in photosynthesis?|oxygen|carbon dioxide|nitrogen|hydrogen
Which gas do animals breathe in to live?|oxygen|helium|carbon monoxide|neon
Which planet is closest to the Sun?|Mercury|Venus|Earth|Mars
Which planet is known as the Red Planet?|Mars|Venus|Jupiter|Mercury
Which planet is the largest in the solar system?|Jupiter|Saturn|Neptune|Earth
Which planet is famous for bright rings?|Saturn|Jupiter|Uranus|Mars
Which planet has the hottest surface?|Venus|Mercury|Mars|Earth
How many planets are in the solar system?|8|7|9|10
Earth orbits which star?|the Sun|Polaris|Sirius|Alpha Centauri
What does Earth orbit once each year?|the Sun|the Moon|Mars|Jupiter
How many moons does Earth have?|1|0|2|4
How many moons does Mars have?|2|0|1|4
Which is the largest moon in the solar system?|Ganymede|Titan|the Moon|Europa
A light-year measures which kind of quantity?|distance|time|mass|temperature
Which force keeps planets in orbit around the Sun?|gravity|magnetism|friction|buoyancy
The SI unit of force is the what?|newton|joule|watt|pascal
The SI unit of energy is the what?|joule|watt|newton|volt
The SI unit of power is the what?|watt|joule|ampere|ohm
The SI unit of electric current is the what?|ampere|volt|ohm|watt
The SI unit of electrical resistance is the what?|ohm|volt|ampere|farad
Water boils at what temperature at sea level in Celsius?|100|0|50|212
Water freezes at what temperature in Celsius?|0|32|100|-10
Absolute zero is which temperature on the Kelvin scale?|0|100|-273|273
How many bones are in the adult human body?|206|106|306|186
How many chambers does the human heart have?|4|2|3|5
Which blood cells carry oxygen?|red blood cells|white blood cells|platelets|plasma cells
Which organ pumps blood?|heart|liver|lung|kidney
Which organ produces insulin?|pancreas|liver|stomach|spleen
Which organ filters waste from the blood into urine?|kidney|heart|lung|stomach
Humans normally have how many chromosomes?|46|23|48|92
DNA stands for which name?|deoxyribonucleic acid|ribonucleic acid|dinitrogen acid|dynamic nucleic aggregate
RNA stands for which name?|ribonucleic acid|deoxyribonucleic acid|ribose nitrate acid|random nucleic aggregate
Which cell part is often called the powerhouse of the cell?|mitochondrion|nucleus|ribosome|chloroplast
Photosynthesis in plant cells happens mainly in which part?|chloroplast|mitochondrion|nucleus|vacuole
Which sense organ detects light?|eye|ear|nose|skin
Which sense organ detects sound?|ear|eye|tongue|nose
A baby human grows for about how many months before birth?|9|6|12|3
Which vitamin is produced in skin exposed to sunlight?|vitamin D|vitamin C|vitamin B12|vitamin K
Which mineral is named in hemoglobin and helps carry oxygen?|iron|calcium|sodium|zinc
How many legs does an insect have?|6|4|8|10
How many legs does a spider have?|8|6|4|10
A baby frog is called a what?|tadpole|pupa|larva|calf
A group of lions is called a what?|pride|pack|herd|flock
Which mammal lays eggs?|platypus|dolphin|bat|whale
Which bird cannot fly and lives in Antarctica?|penguin|ostrich|emu|kiwi
Bees make which sweet food?|honey|syrup|nectar|wax
Which animal is the largest on Earth?|blue whale|elephant|giraffe|great white shark
A caterpillar becomes which insect?|butterfly|spider|beetle|ant
Which farm animal gives us wool?|sheep|cow|pig|goat
Which animal is known for a long neck?|giraffe|zebra|camel|kangaroo
Fish breathe using which body part?|gills|lungs|spiracles|skin pores
Which big cat has stripes?|tiger|lion|leopard|cheetah
Which animal carries its young in a pouch?|kangaroo|rabbit|panda|beaver
Cows are raised mainly for milk and which other product?|beef|wool|eggs|honey
Which bird is a symbol often linked with peace?|dove|crow|eagle|owl
How many sides does a triangle have?|3|4|5|6
How many sides does a hexagon have?|6|5|8|4
How many degrees are in a right angle?|90|45|180|360
About what number is pi?|3.14|2.17|1.41|4.20
How many minutes are in one hour?|60|30|100|24
How many hours are in one day?|24|12|48|36
How many days are in a week?|7|5|10|14
How many months are in a year?|12|10|6|52
How many years are in a decade?|10|100|5|20
How many years are in a century?|100|10|1000|50
How many years are in a millennium?|1000|100|500|10000
A leap day falls on which date?|February 29|February 28|March 1|April 31
How many seconds are in one minute?|60|100|30|10
How many degrees are in a full circle?|360|180|90|100
The square root of 9 is which number?|3|2|4|9
What is 10 squared?|100|20|50|1000
How many centimeters are in one meter?|100|10|1000|12
How many millimeters are in one centimeter?|10|100|1000|5
How many grams are in one kilogram?|1000|100|10|500
Water at room temperature is usually in which state?|liquid|solid|gas|plasma
Ice is water in which state?|solid|liquid|gas|plasma
Steam is water in which state?|gas|solid|liquid|plasma
Which tool measures temperature?|thermometer|barometer|ammeter|odometer
Which tool measures air pressure?|barometer|thermometer|speedometer|altimeter
Sound travels fastest through which of these?|steel|air|a vacuum|cotton
Light travels fastest through which of these?|a vacuum|water|glass|diamond
A magnet attracts which metal?|iron|wood|plastic|glass
Opposite electric charges do what?|attract|repel|vanish|freeze
Like poles of two magnets do what?|repel|attract|melt|fuse
The three states of matter taught first are solid, liquid, and what?|gas|plasma|gel|foam
Which color is made by mixing blue and yellow paint?|green|purple|orange|brown
Which color is made by mixing red and blue paint?|purple|green|orange|pink
A rainbow is caused by light doing what in water drops?|refracting|reflecting only|absorbing|freezing
The Sun rises in which direction?|east|west|north|south
The Sun sets in which direction?|west|east|south|north
Which season comes after winter in the northern hemisphere?|spring|summer|autumn|monsoon
Which season comes after summer in the northern hemisphere?|autumn|spring|winter|dry season
Earth rotates once in about how long?|one day|one hour|one month|one year
The Moon orbits Earth about once each what?|month|day|year|week
High and low ocean tides are caused mainly by which body?|the Moon|Mars|Venus|Jupiter
Which layer of Earth is liquid metal and lies under the mantle?|outer core|crust|inner core|atmosphere
The ozone layer is part of which atmosphere layer?|stratosphere|troposphere|mesosphere|exosphere
Which gas is most common in Earth's atmosphere?|nitrogen|oxygen|carbon dioxide|argon
About what fraction of Earth's surface is ocean?|seven tenths|one tenth|one half|nine tenths
A volcano releases which hot molten rock?|magma|granite|limestone|quartz
An earthquake's strength is often given on which scale?|Richter|Beaufort|Mohs|pH
The Mohs scale measures which property of minerals?|hardness|density|color|age
Which rock is formed from cooled lava?|igneous|sedimentary|metamorphic|chalk
Limestone is which kind of rock?|sedimentary|igneous|metallic|glacial
Who wrote the play Hamlet?|William Shakespeare|Charles Dickens|Mark Twain|Jane Austen
Who wrote Romeo and Juliet?|William Shakespeare|Homer|Sophocles|Moliere
Who wrote the novel 1984?|George Orwell|Aldous Huxley|Ray Bradbury|Jules Verne
Who wrote Pride and Prejudice?|Jane Austen|Emily Bronte|Mary Shelley|Virginia Woolf
The Odyssey is traditionally credited to which poet?|Homer|Virgil|Ovid|Sappho
Don Quixote was written by which author?|Miguel de Cervantes|Gabriel Garcia Marquez|Pablo Neruda|Lope de Vega
The novel Frankenstein was written by which author?|Mary Shelley|Bram Stoker|Edgar Allan Poe|H. G. Wells
Who wrote The Raven?|Edgar Allan Poe|Walt Whitman|Robert Frost|Emily Dickinson
A Christmas Carol was written by which author?|Charles Dickens|Mark Twain|Lewis Carroll|Oscar Wilde
Who painted the Mona Lisa?|Leonardo da Vinci|Michelangelo|Raphael|Donatello
Who painted the ceiling of the Sistine Chapel?|Michelangelo|Leonardo da Vinci|Botticelli|Caravaggio
Which artist cut off part of his own ear?|Vincent van Gogh|Claude Monet|Pablo Picasso|Salvador Dali
The Starry Night was painted by which artist?|Vincent van Gogh|Claude Monet|Paul Cezanne|Edvard Munch
The Persistence of Memory was painted by which artist?|Salvador Dali|Pablo Picasso|Joan Miro|Rene Magritte
How many keys does a standard piano have?|88|76|61|108
Which composer wrote the Fifth Symphony often called fate?|Ludwig van Beethoven|Wolfgang Amadeus Mozart|Johann Sebastian Bach|Franz Schubert
Which composer wrote The Magic Flute?|Wolfgang Amadeus Mozart|Giuseppe Verdi|Richard Wagner|Johann Strauss
The Four Seasons concertos were written by which composer?|Antonio Vivaldi|Johann Sebastian Bach|George Frideric Handel|Joseph Haydn
A violin has how many strings?|4|5|6|8
Which instrument uses a keyboard and pipes of air?|organ|harp|drum|flute
Jazz is a music style that began in which country?|United States|Brazil|France|Cuba
The ballet Swan Lake was composed by which composer?|Pyotr Ilyich Tchaikovsky|Igor Stravinsky|Sergei Prokofiev|Claude Debussy
Who is credited with inventing the telephone?|Alexander Graham Bell|Thomas Edison|Nikola Tesla|Guglielmo Marconi
Who is credited with a practical electric light bulb?|Thomas Edison|Alexander Graham Bell|James Watt|Michael Faraday
The printing press with movable type in Europe is linked to which person?|Johannes Gutenberg|Martin Luther|Galileo Galilei|Isaac Newton
Who developed the theory of general relativity?|Albert Einstein|Isaac Newton|Niels Bohr|Marie Curie
Who stated the three laws of motion used in classical mechanics?|Isaac Newton|Galileo Galilei|Johannes Kepler|Albert Einstein
Penicillin was discovered by which scientist?|Alexander Fleming|Louis Pasteur|Robert Koch|Jonas Salk
Who proposed that Earth orbits the Sun in a famous 1543 book?|Nicolaus Copernicus|Ptolemy|Tycho Brahe|Aristotle
The first successful powered airplane flight is credited to which brothers?|Wright brothers|Montgolfier brothers|Grimm brothers|Warner brothers
Who discovered radium together with Pierre Curie?|Marie Curie|Lise Meitner|Rosalind Franklin|Ada Lovelace
The World Wide Web was proposed by which scientist?|Tim Berners-Lee|Bill Gates|Steve Jobs|Alan Turing
Which ancient civilization built the pyramids at Giza?|Egyptians|Romans|Greeks|Persians
The city of Rome was the center of which ancient empire?|Roman Empire|Ottoman Empire|Mongol Empire|British Empire
The Great Wall is in which country?|China|Japan|India|Mongolia
Independence Day in the United States is on which date?|July 4|July 14|June 6|May 5
The French national day known as Bastille Day is on which date?|July 14|July 4|August 15|November 11
World War I began in which year?|1914|1918|1939|1905
World War II ended in which year?|1945|1939|1918|1950
The Berlin Wall fell in which year?|1989|1961|1991|1975
Christopher Columbus reached the Americas in which year?|1492|1776|1066|1215
The Magna Carta was signed in which century?|13th|15th|18th|10th
Nelson Mandela was a leader of which country?|South Africa|Kenya|Nigeria|Ghana
Mahatma Gandhi led independence efforts in which country?|India|Pakistan|Indonesia|Egypt
The Inca empire was centered in which mountain range?|Andes|Himalayas|Alps|Urals
The Aztec capital Tenochtitlan stood at the site of which modern city?|Mexico City|Lima|Bogota|Havana
Which ship sank in 1912 after hitting an iceberg?|Titanic|Lusitania|Mayflower|Endeavour
Apollo 11 landed humans on which body?|the Moon|Mars|Venus|an asteroid
The first human in space was which cosmonaut?|Yuri Gagarin|Neil Armstrong|John Glenn|Buzz Aldrin
Which document begins We the People?|US Constitution|Declaration of Independence|Magna Carta|Bill of Rights
The United Nations has its headquarters in which city?|New York|Geneva|Paris|London
NATO is which kind of organization?|military alliance|trade union|space agency|health charity
The euro currency was introduced for cash use in which year?|2002|1992|2010|1985
Which ocean is the smallest?|Arctic|Indian|Atlantic|Pacific
Which is the longest river in the United States?|Missouri|Mississippi|Colorado|Rio Grande
The Thames flows through which city?|London|Paris|Dublin|Edinburgh
The Seine flows through which city?|Paris|Lyon|Brussels|Geneva
The Danube flows into which sea?|Black Sea|Baltic Sea|North Sea|Caspian Sea
Mount Fuji is in which country?|Japan|China|South Korea|Nepal
The Andes run along which side of South America?|west|east|north|central plains
The Sahara is mostly which kind of landscape?|desert|rainforest|tundra|marsh
Antarctica is which kind of place?|a continent|an ocean|a country|a peninsula of Africa
Greenland is politically part of which kingdom?|Denmark|Norway|Canada|Iceland
The island of Sicily belongs to which country?|Italy|Greece|Spain|Malta
Corsica is a region of which country?|France|Italy|Spain|Portugal
The city of Istanbul spans which two continents?|Europe and Asia|Africa and Europe|Asia and Australia|Europe and Africa
Which canal links the Mediterranean Sea and the Red Sea?|Suez Canal|Panama Canal|Kiel Canal|Erie Canal
The Dead Sea is known for water that is very what?|salty|fresh|frozen|acidic
Niagara Falls is on the border of the United States and which country?|Canada|Mexico|Cuba|Ireland
The Grand Canyon was carved mainly by which river?|Colorado River|Mississippi River|Columbia River|Rio Grande
Yosemite is a national park in which US state?|California|Colorado|Utah|Arizona
The Statue of Liberty was a gift from which country?|France|United Kingdom|Italy|Spain
Big Ben is a clock tower in which city?|London|New York|Sydney|Dublin
The Eiffel Tower is in which city?|Paris|Brussels|Rome|Berlin
The Colosseum is in which city?|Rome|Athens|Istanbul|Madrid
The Taj Mahal is in which country?|India|Pakistan|Bangladesh|Nepal
Machu Picchu is in which country?|Peru|Mexico|Ecuador|Chile
The Kremlin is in which city?|Moscow|Kyiv|Warsaw|Prague
Christ the Redeemer statue overlooks which city?|Rio de Janeiro|Sao Paulo|Buenos Aires|Lisbon
The Sydney Opera House is in which country?|Australia|New Zealand|United Kingdom|Canada
Which planet is third from the Sun?|Earth|Mars|Venus|Jupiter
How many moons does Mercury have?|0|1|2|4
Saturn's largest moon is named what?|Titan|Europa|Io|Triton
Neptune's largest moon is named what?|Triton|Titan|Callisto|Phobos
The asteroid belt lies between which two planets?|Mars and Jupiter|Earth and Mars|Jupiter and Saturn|Venus and Earth
Halley's Comet returns about every how many years?|76|12|200|1000
The North Star is also called what?|Polaris|Sirius|Vega|Betelgeuse
Orion is which kind of sky pattern?|a constellation|a planet|a galaxy|a comet
The Milky Way is which kind of object?|a galaxy|a star|a planet|a nebula only
Our galaxy is named what?|the Milky Way|Andromeda|the Sombrero|Triangulum
The closest star to the Sun is in which system?|Alpha Centauri|Sirius|Betelgeuse|Polaris
A solar eclipse happens when the Moon blocks which body?|the Sun|Earth|Mars|Venus
A lunar eclipse happens when Earth blocks sunlight from reaching which body?|the Moon|the Sun|Venus|Mars
Day and night are caused by which motion of Earth?|rotation|revolution around the Sun|the Moon's orbit|plate drift
Seasons are caused mainly by Earth's tilt and which motion?|orbit around the Sun|daily rotation only|the Moon's pull|solar flares
Which blood type is the universal donor for red cells?|O negative|AB positive|A positive|B negative
Which blood type is the universal recipient for red cells?|AB positive|O negative|A negative|B positive
Insulin lowers the level of which substance in the blood?|glucose|sodium|iron|calcium
Hemoglobin is found in which cells?|red blood cells|nerve cells|fat cells|bone cells
The femur is a bone in which part of the body?|thigh|forearm|skull|rib cage
The skull protects which organ?|brain|heart|liver|stomach
The smallest bones in the human body are in which organ?|ear|nose|hand|knee
How many lungs does a typical human have?|2|1|3|4
The trachea is another name for which airway?|windpipe|food pipe|aorta|ureter
Food is absorbed mainly in which organ?|small intestine|stomach|large intestine|esophagus
Bile is stored in which organ?|gallbladder|pancreas|spleen|appendix
The largest internal organ in the human body is the what?|liver|brain|heart|kidney
Teeth are used mainly for which first step of digestion?|chewing|swallowing|absorbing|filtering
Sweat helps the body do what?|cool down|make blood|store fat|grow hair
The colored part of the eye is called the what?|iris|pupil|retina|lens
The clear front window of the eye is called the what?|cornea|iris|optic nerve|sclera
Which part of the eye changes shape to focus light?|lens|iris|pupil|eyelid
Humans taste with which organ?|tongue|nose|ear|skin only
The five basic tastes include sweet, sour, salty, bitter, and what?|umami|spicy|minty|cold
A calorie is a unit of which quantity?|energy|mass|length|electric charge
The freezing point of water on the Fahrenheit scale is what?|32|0|100|212
Normal human body temperature is about how many degrees Celsius?|37|30|42|25
Which gas do humans exhale in larger amounts than they inhale?|carbon dioxide|oxygen|nitrogen|helium
Yeast makes bread rise by producing which gas?|carbon dioxide|oxygen|hydrogen|nitrogen
Rust forms when iron reacts with oxygen and what?|water|salt only|gold|helium
Which acid is found in the stomach?|hydrochloric acid|acetic acid|citric acid|sulfuric acid
Citrus fruits are rich in which vitamin?|vitamin C|vitamin D|vitamin B12|vitamin K
Carrots are known for a pigment the body can turn into which vitamin?|vitamin A|vitamin C|vitamin E|vitamin K
Milk is a common food source of which mineral for bones?|calcium|iron|iodine|zinc
Iodine is added to table salt to support which gland?|thyroid|pancreas|adrenal|pituitary
The process plants use to make food from light is called what?|photosynthesis|respiration|fermentation|digestion
The green pigment in leaves is called what?|chlorophyll|melanin|keratin|hemoglobin
A tree's rings can show its what?|age|height only|leaf color|seed type
Which part of a plant takes in water from soil?|roots|flowers|fruit|bark only
Pollen is produced by which plant part?|flower|root|bark|seed coat
A fruit develops from which plant part?|flower|root|leaf|stem
Potatoes are which kind of plant part?|tuber|fruit|flower|leaf
A tomato is botanically which kind of plant part?|fruit|root|leaf|tuber
Which grain is used to make most bread flour?|wheat|rice|corn|oats
Rice is the seed of which kind of plant?|a grass|a tree|a vine|a cactus
Coffee beans come from which part of the plant?|seed|leaf|bark|root
Tea is made from which part of the tea plant?|leaves|seeds|roots|flowers
Chocolate comes from the seeds of which tree?|cacao|coffee|olive|maple
Olive oil is pressed from which fruit?|olives|grapes|avocados|coconuts
Maple syrup comes from the sap of which tree?|maple|oak|pine|birch
Which spice is made from dried flower buds?|cloves|cinnamon|pepper|ginger
Black pepper comes from which part of its plant?|fruit|root|leaf|bark
Cinnamon comes from which part of a tree?|bark|seed|flower|sap
Which metal is liquid at room temperature?|mercury|iron|aluminum|copper
Which metal is used in electrical wires because it conducts well?|copper|lead|tin|zinc
Steel is mainly iron mixed with which element?|carbon|gold|helium|sulfur
Bronze is an alloy of copper and which metal?|tin|zinc|nickel|lead
Brass is an alloy of copper and which metal?|zinc|tin|iron|silver
Aluminum is extracted from which ore?|bauxite|hematite|galena|quartz
The main ore of iron is called what?|hematite|bauxite|halite|gypsum
Which noble gas is used in balloons because it is light and inert?|helium|neon|argon|krypton
Which gas makes up most of the bubbles in soda?|carbon dioxide|oxygen|hydrogen|nitrogen
Dry ice is the solid form of which substance?|carbon dioxide|water|nitrogen|salt
The boiling point of water decreases when you do what to pressure?|lower it|raise it|keep it fixed|add salt only
A pulley is a simple machine that changes the direction of a what?|force|color|temperature|charge
A lever turns around a point called the what?|fulcrum|axle|gear|load
An inclined plane is another name for a what?|ramp|wheel|screw|wedge only
Which simple machine is a ramp wrapped around a cylinder?|screw|pulley|lever|wedge
The unit of frequency is the what?|hertz|watt|lux|mole
One kilometer is how many meters?|1000|100|10|500
One mile is longer than one what?|kilometer|light-year|nautical day|league of ten kilometers
The speed of light in a vacuum is about how many kilometers per second?|300000|300|3000|30
Sound does not travel through which of these?|a vacuum|water|steel|air
An echo is sound that has done what?|reflected|been absorbed|stopped|frozen
A prism splits white light into which pattern?|a spectrum|a shadow|a laser|a single color
The primary colors of light are red, green, and what?|blue|yellow|black|white
The primary colors of paint include red, yellow, and what?|blue|green|white|black
A convex lens can do what to light?|focus it|block all of it|make it colder|remove its color
Which device stores electric charge?|capacitor|resistor|fuse|transformer
A fuse in a circuit is meant to do what when current is too high?|melt and open|speed the current|store the charge|amplify the voltage
Which particle has a negative electric charge?|electron|proton|neutron|photon
Which particle is in the nucleus and has no charge?|neutron|electron|proton|positron
The atomic number equals the number of which particles?|protons|neutrons|electrons only in ions|photons
Isotopes of an element differ in the number of which particles?|neutrons|protons|electrons always|nuclei
A molecule of oxygen gas has how many oxygen atoms?|2|1|3|8
Ozone is a form of oxygen with how many atoms in each molecule?|3|1|2|4
The formula of ozone is what?|O3|O2|CO3|H2O2
Hydrogen peroxide has which formula?|H2O2|H2O|HO|H2O3
Methane is the main component of which fuel gas?|natural gas|propane only|hydrogen gas|coal gas only
The chemical formula of methane is what?|CH4|C2H6|CO2|C6H12O6
Glucose has which chemical formula?|C6H12O6|C2H5OH|NaHCO3|CaCO3
Ethanol is the alcohol found in which drinks?|beer and wine|milk|orange juice|coffee
Baking soda is which compound?|sodium bicarbonate|sodium chloride|calcium carbonate|potassium nitrate
Chalk and limestone are mostly which compound?|calcium carbonate|sodium chloride|silicon dioxide|iron oxide
Quartz is a crystal of which compound?|silicon dioxide|calcium carbonate|sodium chloride|aluminum oxide
Glass is made mainly from melted what?|sand|wood|clay|salt
Concrete is a mix of cement, water, and what?|aggregate|glass|rubber|oil
The process of a liquid becoming a gas is called what?|evaporation|condensation|sublimation|deposition
The process of a gas becoming a liquid is called what?|condensation|evaporation|melting|freezing
The process of a solid becoming a gas without becoming liquid is called what?|sublimation|melting|condensation|ionization
Dew on grass in the morning is water that has done what?|condensed|sublimated|frozen from lava|boiled
Frost is water that has frozen from which state in the air?|vapor|liquid rain only|ice already on the ground|magma
A compass needle points toward which magnetic direction?|north|south|east|west
Earth's magnetic poles are near which geographic regions?|the poles|the equator|the tropics only|the date line only
Latitude lines run which way around Earth?|east and west|north and south only as meridians|diagonally only|in spirals
Longitude lines meet at which places?|the poles|the equator|the prime city|sea level
The equator is at which latitude?|0 degrees|90 degrees|45 degrees|180 degrees
The prime meridian passes through which observatory town?|Greenwich|Paris|Rome|Cairo
The International Date Line is near which longitude?|180 degrees|0 degrees|90 degrees|45 degrees
Which hemisphere contains Australia?|Southern|Northern|only the Eastern is a hemisphere name|Arctic
Which hemisphere contains most of Europe?|Northern|Southern|Antarctic|Oceanic
The Tropic of Cancer is in which hemisphere?|Northern|Southern|both equally|neither
Daylight saving time changes the clock to shift what?|daylight hours|the date line|Earth's tilt|the Moon's phase
A year on Earth is about how many days?|365|360|400|300
A leap year has how many days?|366|365|364|367
February has 28 days except in which kind of year?|a leap year|a century only|a solar maximum|a full moon year
Which month has 30 days and follows April?|June|July|March|May
Which month has 31 days and follows June?|July|August|May|September
Halloween is on which date?|October 31|October 30|November 1|September 31
Christmas Day is on which date?|December 25|December 24|January 6|November 25
New Year's Day is on which date?|January 1|December 31|January 6|March 1
Which day is named for the Norse god Odin or Woden?|Wednesday|Thursday|Friday|Tuesday
Which day is named for the Roman god Saturn?|Saturday|Sunday|Monday|Friday
The Olympic Games were revived in modern times in which city in 1896?|Athens|Paris|London|Rome
A marathon race is named after a battle in which ancient country?|Greece|Rome|Persia|Egypt
Soccer is also called what in many countries?|football|handball|rugby|cricket
How many players from one team are on the field in soccer?|11|9|5|15
How many players from one team are on the court in basketball?|5|6|7|11
A baseball diamond has how many bases?|4|3|5|6
Tennis scoring uses the word love for which number?|0|15|1|40
A chess board has how many squares?|64|32|100|81
Each side starts a chess game with how many pawns?|8|16|4|2
The king in chess can move how many squares at a time, aside from castling?|1|2|any number|as a knight
Which chess piece moves in an L shape?|knight|bishop|rook|queen
A standard deck of playing cards has how many cards?|52|48|54|36
How many suits are in a standard deck of cards?|4|3|5|2
The four card suits include hearts, diamonds, clubs, and what?|spades|stars|crowns|shields
Which continent has the most countries?|Africa|Europe|Asia|South America
Which is the largest country by land area?|Russia|Canada|China|United States
Which is the most populous country?|India|China|United States|Indonesia
The city of Tokyo is in which country?|Japan|China|South Korea|Taiwan
The city of Cairo is in which country?|Egypt|Morocco|Tunisia|Sudan
The city of Lagos is in which country?|Nigeria|Ghana|Kenya|South Africa
The city of Nairobi is in which country?|Kenya|Tanzania|Uganda|Ethiopia
The city of Bangkok is in which country?|Thailand|Vietnam|Cambodia|Laos
The city of Hanoi is the capital of which country?|Vietnam|Thailand|Malaysia|Philippines
What is the capital of Vietnam?|Hanoi|Ho Chi Minh City|Bangkok|Phnom Penh
What is the capital of Uruguay?|Montevideo|Asuncion|Sucre|Paramaribo
What is the capital of Chile?|Santiago|Lima|Quito|La Paz
What is the capital of Peru?|Lima|Quito|Bogota|Caracas
What is the capital of Colombia?|Bogota|Caracas|Quito|Panama City
What is the capital of Morocco?|Rabat|Casablanca|Marrakesh|Tunis
What is the capital of Nigeria?|Abuja|Lagos|Accra|Nairobi
What is the capital of South Africa's executive branch?|Pretoria|Cape Town|Johannesburg|Durban
What is the capital of Saudi Arabia?|Riyadh|Jeddah|Mecca|Dubai
What is the capital of Iran?|Tehran|Baghdad|Damascus|Kabul
What is the capital of Iraq?|Baghdad|Tehran|Amman|Beirut
What is the capital of Israel?|Jerusalem|Tel Aviv|Haifa|Amman
What is the capital of Pakistan?|Islamabad|Karachi|Lahore|Dhaka
What is the capital of Bangladesh?|Dhaka|Kathmandu|Colombo|Yangon
What is the capital of Indonesia?|Jakarta|Manila|Kuala Lumpur|Singapore
What is the capital of the Philippines?|Manila|Jakarta|Bangkok|Hanoi
What is the capital of Malaysia?|Kuala Lumpur|Singapore|Jakarta|Bandar Seri Begawan
Singapore is both a city and a what?|country|province of China|state of India|island of Japan
What is the capital of Finland?|Helsinki|Oslo|Stockholm|Tallinn
What is the capital of Denmark?|Copenhagen|Oslo|Reykjavik|Helsinki
What is the capital of Iceland?|Reykjavik|Oslo|Dublin|Bergen
What is the capital of Hungary?|Budapest|Vienna|Prague|Bucharest
What is the capital of the Czech Republic?|Prague|Bratislava|Vienna|Warsaw
What is the capital of Ukraine?|Kyiv|Minsk|Warsaw|Bucharest
What is the capital of Romania?|Bucharest|Sofia|Budapest|Belgrade
What is the capital of Bulgaria?|Sofia|Bucharest|Athens|Belgrade
What is the capital of Croatia?|Zagreb|Split|Ljubljana|Sarajevo
"""

def _build() -> tuple[tuple[str, str, str, str, str], ...]:
    rows: list[tuple[str, str, str, str, str]] = []
    seen: set[str] = set()
    for raw in _ROWS.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = [part.strip() for part in line.split("|")]
        if len(parts) != 5:
            raise ValueError(f"facts row needs 5 fields: {line}")
        question, answer, *distractors = parts
        key = question.casefold()
        if key in seen:
            raise ValueError(f"duplicate facts question: {question}")
        seen.add(key)
        choices = [answer, *distractors]
        folded = [choice.casefold() for choice in choices]
        if len(set(folded)) != 4 or any(not choice for choice in choices):
            raise ValueError(f"facts choices must be four distinct texts: {question}")
        rows.append((question, answer, distractors[0], distractors[1], distractors[2]))
    return tuple(rows)


POOL: tuple[tuple[str, str, str, str, str], ...] = _build()
