"""
Intent-labeled training data for the multi-class classifier.

Four public artifacts:

  LABELED_SENTENCES   — dict[label, list[examples]] for the 6 minority classes
                        (greeting / thanks / farewell / how_are_you / identity /
                        meta_conversational). The 7th class (task) is sourced from
                        the PDF→Ollama pipeline at runtime.

  GREETING_OPENERS    — opener strings prepended to task sentences by
                        generate_greeting_task_pairs() to teach the model that
                        opener+technical-content = task (not greeting).

  TASK_PATTERNS       — hand-curated task counter-examples appended to the task
                        corpus AFTER subsampling, so they're always present in
                        training. Targets known misroute patterns (currently
                        `what does X do?` leaking into identity).

  PROBES              — held-out (input, expected_label) test pairs run after
                        training to surface regressions.

All four are pure data — no behavior, no imports beyond typing.
"""


LABELED_SENTENCES: dict[str, list[str]] = {
    # ────────────────────────────────────────────────────────────────────────────
    "greeting": [
        # bare openers
        "hi", "hello", "hey", "howdy", "yo", "sup", "greetings", "hiya", "heya",
        "morn", "helo", "hai", "ello", "ay", "yello",
        # repeated / informal
        "hey hey", "hi hi", "hihi", "hey hey hey", "heyo", "heey", "yoo", "yooo",
        "heyaa", "hiya hiya",
        # time-of-day
        "good morning", "good afternoon", "good evening", "good day", "good night",
        "good morning!", "good afternoon!", "good evening!", "good night!",
        "good morning :)", "good morning :-)", "morning :)", "morning!", "evening!",
        "morning", "afternoon", "evening", "good morn", "good morrow",
        "gm", "gn", "gm!", "gn!", "gm everyone", "gn everyone",
        "good morning all", "good afternoon all", "good evening all",
        "good morning team", "good afternoon team", "good evening team",
        "good morning everyone", "good afternoon everyone",
        # with short suffix
        "hi there", "hello there", "hey there", "hi all", "hello all", "hey all",
        "hi everyone", "hello everyone", "hey everyone", "hi team", "hello team",
        "hey team", "hi folks", "hello folks", "hey folks", "hey guys", "hi guys",
        "hello guys", "hi y'all", "hey y'all", "hi people", "hello people",
        "morning all", "morning team", "morning everyone", "morning folks",
        # bot-addressed
        "hi document rag", "hello document rag", "hey document rag", "good morning document rag",
        "good afternoon document rag", "good evening document rag", "morning document rag",
        "hi bot", "hello bot", "hey bot", "hi assistant", "hello assistant",
        "hey assistant", "hi there bot", "hello there assistant", "hi there document rag",
        # stacked / chained
        "hi, good morning", "hello, good morning", "hey, good morning",
        "good morning, hi", "good morning, hello", "hi, hello", "hello, hi",
        "hey, hi", "hi, hey", "hello hi", "hi hello", "hey hi", "hi there hello",
        # punctuation + caps
        "HI", "HELLO", "Hey!", "Hi!", "Hello!", "HEY", "HEYY", "hi.", "hello.",
        "hey.", "Hi?", "Hello??", "HI THERE", "Good Morning", "Good Morning!",
        "GOOD MORNING", "Good Afternoon", "Good Evening", "Good Night",
        "Hi there!", "Hello there!", "Hey there!",
        # extended vowels
        "heyy", "heyyy", "heyyyy", "hiii", "hiiii", "helloo", "hellooo", "hii",
        "hiyaaa", "yooo", "heyooo", "hellloo", "hiiiii", "heyooooo",
        # what's up family
        "what's up", "whats up", "what's up?", "whats up?", "what's up!",
        "wassup", "wazzup", "wuzzup", "wsup", "whatsup", "what is up",
        "whaddup", "waddup", "wadup", "sup!",
        "what's up document rag", "whats up document rag", "what's up bot",
        "what's up everyone", "what's up team", "what's up all", "what's up folks",
        "sup all", "sup everyone", "sup team", "sup folks",
        # seasonal
        "happy new year", "happy new year!", "merry christmas", "merry christmas!",
        "happy holidays", "happy diwali", "happy eid", "happy hanukkah",
        "happy birthday", "happy friday", "happy monday", "happy weekend",
        "happy thanksgiving", "happy easter", "season's greetings", "happy lunar new year",
        # pure apologetic openers (no task content)
        "excuse me", "pardon me", "sorry to bother you", "apologies for bothering you",
        "sorry for interrupting", "pardon the interruption", "excuse the interruption",
        "sorry to interrupt",
        # non-English
        # French
        "bonjour", "bonjour!", "bonjour :)", "bonjour document rag", "bonjour tout le monde",
        "salut", "salut!", "salut document rag", "coucou", "bonsoir", "bonsoir!",
        "bonne journée", "bonne soirée", "allô",
        # Spanish
        "hola", "hola!", "hola :)", "hola document rag", "hola amigo", "hola amigos",
        "buenos dias", "buenos dias!", "buenas tardes", "buenas noches", "buenas",
        "buen dia", "buenas!", "hola que tal",
        # Portuguese
        "olá", "ola", "ola!", "olá!", "olá document rag", "ola document rag",
        "bom dia", "boa tarde", "boa noite", "oi", "oi!", "oi document rag",
        # Italian
        "salve", "buongiorno", "buongiorno!", "buonasera", "buonasera!",
        "buongiorno a tutti", "buonasera a tutti", "buon giorno",
        # German
        "guten morgen", "guten morgen!", "guten tag", "guten tag!", "guten abend",
        "hallo", "hallo!", "hallo document rag", "servus", "moin", "moin moin", "gruezi",
        # Hindi / Indian languages
        "namaste", "namaste!", "namaste document rag", "namaskar", "namaskaram", "pranam",
        "sat sri akaal", "vanakkam", "vanakkam!", "nomoshkar", "shubh prabhat",
        "suprabhat", "suprabhat!",
        # Japanese
        "konnichiwa", "konnichiwa!", "konichiwa", "konichiwa!",
        "ohayou", "ohayou!", "ohayo", "ohayou gozaimasu", "ohayō",
        "konbanwa", "konbanwa!", "yoroshiku",
        # Korean
        "annyeong", "annyeong!", "annyeonghaseyo", "yeoboseyo",
        # Chinese
        "ni hao", "ni hao!", "nin hao", "zaoshang hao", "wanshang hao",
        "ni hao ma", "dajia hao",
        # Arabic
        "marhaba", "marhaba!", "ahlan", "ahlan wa sahlan", "salam", "salaam",
        "as-salamu alaykum", "salam alaikum",
        # Hebrew
        "shalom", "shalom!", "shalom aleichem", "boker tov", "erev tov", "lehitra'ot",
        # Hawaiian / Pacific
        "aloha", "aloha!", "aloha kakahiaka", "talofa", "kia ora",
        # African
        "sawubona", "sawubona!", "sanibonani", "habari", "jambo", "jambo!",
        "molo", "dumela",
    ],
    # ────────────────────────────────────────────────────────────────────────────
    "thanks": [
        # bare
        "thanks", "thank you", "thanks!", "thank you!", "thanks.", "thank you.",
        "ty", "tysm", "thx", "thnx", "thanku", "thank u", "thnks", "thanx",
        "thaaanks", "thaaanks!", "thanksss",
        # qualifiers
        "thanks a lot", "thanks a ton", "thanks a million", "thank you so much",
        "thanks so much", "thanks very much", "thank you very much",
        "thank you kindly", "thanks again", "thank you again", "thanks once again",
        "many thanks", "much thanks", "much appreciated", "really appreciate it",
        "i really appreciate it", "much obliged", "cheers", "cheers!", "cheers mate",
        "huge thanks", "biggest thanks", "endless thanks",
        # combos / lead-in acknowledgements
        "ok thanks", "okay thanks", "ok thank you", "okay thank you",
        "cool thanks", "great thanks", "awesome thanks", "perfect thanks",
        "ok, thanks", "okay, thanks", "cool, thanks", "great, thanks",
        "awesome, thanks", "perfect, thanks", "alright thanks", "alright, thanks",
        "nice thanks", "nice, thanks", "sweet thanks", "sweet, thanks",
        "got it thanks", "got it, thanks", "understood thanks", "understood, thanks",
        "makes sense thanks", "makes sense, thanks", "gotcha thanks", "gotcha, thanks",
        # bot-addressed
        "thanks bot", "thanks document rag", "thank you document rag", "thanks assistant",
        "thank you assistant", "thanks document rag!", "thank you document rag!",
        "ty document rag", "ty bot", "thx document rag", "thx bot",
        # resolution / acknowledgement of help
        "got it", "all good", "all set", "all done", "we're good",
        "that worked", "that worked, thanks", "that helped", "that helped, thanks",
        "that did it", "that did it, thanks", "perfect, that worked",
        "exactly what i needed", "exactly what i needed, thanks",
        "that's what i needed", "you're a lifesaver", "you're the best",
        "you're awesome", "amazing thanks", "amazing, thanks", "brilliant thanks",
        "brilliant, thanks", "wonderful thanks", "wonderful, thanks",
        "solved it thanks", "solved, thanks", "fixed it thanks", "fixed, thanks",
        # punctuation + caps
        "Thanks!", "THANKS", "Thank You!", "THANK YOU", "Thanks.", "Thank you.",
        "TY", "TYSM", "THX", "Thanks!!", "Thank you!!", "Thanks!!!",
        # appreciation phrases (full sentences)
        "appreciate it", "appreciate that", "i appreciate it", "i appreciate that",
        "i appreciate the help", "i appreciate your help",
        "thanks for your help", "thanks for the help", "thank you for your help",
        "thank you for the help", "thanks for explaining", "thank you for explaining",
        "thanks for clarifying", "thank you for clarifying",
        "thanks for the info", "thank you for the info",
        "thanks for the information", "thank you for the information",
        "thanks for your time", "thank you for your time",
        "thanks for the response", "thank you for the response",
        "thanks for the answer", "thank you for the answer",
        "thanks for the quick reply", "thank you for the quick reply",
        # non-English (~40)
        # Spanish
        "gracias", "gracias!", "muchas gracias", "muchas gracias!", "mil gracias",
        "muchísimas gracias",
        # French
        "merci", "merci!", "merci beaucoup", "merci beaucoup!", "merci bien",
        "mille mercis", "merci infiniment",
        # German
        "danke", "danke!", "danke schön", "danke sehr", "vielen dank", "vielen dank!",
        # Italian
        "grazie", "grazie!", "grazie mille", "grazie mille!", "molte grazie",
        # Portuguese
        "obrigado", "obrigado!", "obrigada", "obrigada!", "muito obrigado",
        "muito obrigada", "valeu",
        # Japanese
        "arigato", "arigato!", "arigatou", "arigatou!", "arigatou gozaimasu",
        "doumo", "doumo arigato",
        # Hindi
        "shukriya", "dhanyavaad", "dhanyawad", "dhanyavaad!", "bahut dhanyavaad",
        "bahut shukriya",
        # Mandarin
        "xiexie", "xiexie!", "xie xie", "duo xie",
        # Korean
        "kamsahamnida", "gomawo", "gomapseumnida",
        # Arabic
        "shukran", "shukran!", "shukran jazilan",
        # Hebrew
        "toda", "toda!", "toda raba",
        # Hawaiian
        "mahalo", "mahalo!", "mahalo nui",
        # extra appreciation framings
        "you helped a lot", "you helped a lot thanks", "you were a big help",
        "you were a big help thanks", "you were really helpful",
        "you were really helpful thanks", "that was helpful",
        "that was helpful, thanks", "that was useful", "that was useful thanks",
        "this was helpful", "this was helpful thanks",
        "thanks that was useful", "thanks that was helpful",
        "perfect that's what i wanted", "perfect, that's what i wanted",
        "perfect that's exactly it", "perfect, that's exactly it",
        # closer-style thanks
        "ok thanks for everything", "thanks for everything",
        "thanks for all the help", "thanks for all your help",
        "thanks for the assistance", "thank you for the assistance",
        "thanks for the support", "thank you for the support",
        "appreciate all the help", "appreciate all your help",
        "appreciate your patience", "appreciate the patience",
        "appreciate your time", "appreciate the time",
        # combined with closer
        "thanks, that's all", "thanks, that'll be all",
        "thanks, we're done", "thanks, all done",
        "thank you, that's all", "thank you, that'll be all",
        "thank you that's everything", "thanks that's everything",
        # quick + dismissive but positive
        "cool ty", "cool, ty", "nice ty", "nice, ty",
        "sweet ty", "sweet, ty", "ace thanks", "ace, thanks",
        "wicked thanks", "wicked, thanks",
        # gratitude templates
        "i can't thank you enough", "cannot thank you enough",
        "thank you from the bottom of my heart", "many many thanks",
        "thanks so much for this", "thank you so much for this",
        "thanks for taking the time", "thank you for taking the time",
    ],
    # ────────────────────────────────────────────────────────────────────────────
    "farewell": [
        # bare
        "bye", "goodbye", "ciao", "later", "adios", "farewell", "cya",
        "bye!", "goodbye!", "ciao!", "later!", "cya!",
        "bye.", "goodbye.", "ciao.",
        # see-you variants
        "see you", "see ya", "see ya!", "see you later", "see you soon",
        "see you tomorrow", "see you next time", "see you next week",
        "see you in a bit", "see you in a sec", "see you around",
        "see you on monday", "see you on friday", "see you next monday",
        "see ya later", "see ya soon", "see ya tomorrow",
        "see you later!", "see ya later!", "see you soon!",
        # take care / well-wishes
        "take care", "take care!", "take it easy", "take it easy!",
        "have a good day", "have a great day", "have a nice day",
        "have a good one", "have a great one", "have a nice one",
        "have a good evening", "have a good night", "have a great weekend",
        "have a nice weekend", "have a good weekend", "enjoy your day",
        "enjoy your evening", "enjoy your weekend", "stay safe", "stay well",
        "all the best", "best regards", "best wishes",
        # night
        "goodnight", "good night", "good night!", "night", "night night",
        "nighty night", "sleep well", "sleep tight", "sweet dreams",
        "good night everyone", "good night all", "good night team",
        # combos with leading ack
        "ok bye", "okay bye", "alright bye", "thanks bye", "thanks, bye",
        "ok, bye", "okay, bye", "alright, bye", "well bye", "well, bye",
        "ok goodbye", "okay goodbye", "alright goodbye", "thanks goodbye",
        "ok ciao", "okay ciao", "alright ciao",
        "ok see ya", "okay see ya", "alright see ya",
        "thanks, see you later", "thanks see you later",
        # casual
        "ttyl", "ttyl!", "talk to you later", "talk later", "talk soon",
        "talk to you soon", "catch you later", "catch ya later", "catch you soon",
        "laters", "laterz", "peace", "peace out", "peace!", "peace out!",
        "im out", "i'm out", "imma head out", "gotta run", "gotta go",
        "i gotta go", "i have to go", "i need to go", "off i go",
        "i'll be off", "signing off", "logging off",
        # bot-addressed
        "bye document rag", "goodbye document rag", "see you document rag", "ciao document rag",
        "bye bot", "goodbye bot", "bye assistant", "goodbye assistant",
        "see ya document rag", "later document rag", "later bot",
        "thanks bye document rag", "thanks document rag bye",
        # extended
        "byee", "byeee", "byeeee", "byebye", "bye-bye", "bye bye",
        "tata", "ta ta", "ta-ta", "tata for now", "ttfn",
        # signoff / closing phrases
        "that's all for now", "that's all", "that'll be all", "we're done",
        "i think we're done", "that's it", "that's it for today", "done for now",
        "i think that's everything", "all done for now",
        # punctuation + caps
        "BYE", "Bye!", "Goodbye!", "GOODBYE", "Bye.", "Goodbye.", "BYE!",
        "BYEE", "GOODBYE!", "Ciao!", "CIAO", "Later!", "LATER",
        # non-English farewells (~40)
        # French
        "au revoir", "au revoir!", "à bientôt", "à plus", "à plus tard",
        "à tout à l'heure", "à demain", "bonne nuit", "bonne soirée à toi",
        "adieu",
        # Spanish
        "adiós", "adiós!", "hasta luego", "hasta pronto", "hasta mañana",
        "hasta la vista", "nos vemos", "chao", "chau",
        # Portuguese
        "tchau", "tchau!", "até logo", "até mais", "até amanhã", "adeus",
        # Italian
        "arrivederci", "arrivederci!", "addio", "a presto", "a dopo", "a domani",
        # German
        "tschüss", "tschüss!", "auf wiedersehen", "auf wiedersehen!",
        "bis bald", "bis später", "bis morgen", "bis dann", "ade",
        # Japanese
        "sayonara", "sayonara!", "mata ne", "mata ashita", "ja ne", "ja mata",
        "oyasumi", "oyasuminasai",
        # Korean
        "annyeong", "annyeonghi gaseyo", "annyeonghi gyeseyo", "jal ga",
        # Mandarin
        "zaijian", "zai jian", "bai bai", "wan an",
        # Hindi
        "alvida", "phir milenge", "phir milenge!", "shubh ratri",
        # Arabic
        "ma'a as-salama", "ma'as-salama", "ila al-liqaa",
        # Hebrew
        "lehitraot", "lehitra'ot", "shalom",
    ],
    # ────────────────────────────────────────────────────────────────────────────
    "how_are_you": [
        # bare
        "how are you", "how are you?", "how are you doing", "how are you doing?",
        "how's it going", "how's it going?", "how is it going", "how do you do",
        "how do you do?", "how are things", "how are things going",
        "how is everything", "how is everything going", "how's everything",
        "how's everything going", "how is life", "how's life", "how's life going",
        "how's your day", "how's your day going", "how is your day",
        "how is your day going", "how's your week", "how was your day",
        "how was your weekend", "how's your week going",
        # how-you-been variants
        "how have you been", "how have you been doing", "how have you been recently",
        "how have you been lately", "how you been", "how you been doing",
        "how have things been", "how have things been going",
        # pleasantries
        "hope you're well", "hope you are well", "hope you're doing well",
        "hope you are doing well", "hope all is well",
        "hope everything is well", "hope everything's well",
        "hope you're having a good day", "hope you are having a good day",
        "hope you're having a great day", "hope you're having a nice day",
        "hope your day is going well", "hope you're having a good one",
        "hope this finds you well", "hope this message finds you well",
        "hope you've been well", "hope you have been well",
        "hope you're keeping well", "hope you're holding up",
        # combined with greeting
        "hi how are you", "hi, how are you", "hi, how are you?",
        "hello how are you", "hello, how are you", "hello, how are you?",
        "hey how are you", "hey, how are you", "hey, how are you?",
        "hi how's it going", "hi, how's it going", "hi, how's it going?",
        "hello how's it going", "hello, how's it going",
        "hey how's it going", "hey, how's it going", "hey, how's it going?",
        "hi how are things", "hello how are things", "hey how are things",
        "good morning how are you", "good morning, how are you",
        "good afternoon how are you", "good evening how are you",
        # punctuation + caps
        "How are you?", "HOW ARE YOU", "How Are You?",
        "How's it going?", "HOW'S IT GOING", "how are u", "how r u",
        "How are u?", "how are ya", "how r ya", "how are u?",
        "HOW ARE YOU DOING", "How Are You Doing?",
        # casual
        "what's good", "what's good?", "whats good", "what's good with you",
        "how you doing", "how you doin", "how ya doing", "how ya doin",
        "you doing ok", "you doing okay", "you doing alright",
        "doing alright?", "doing ok?", "doing okay?", "everything good?",
        "everything alright?", "everything ok?", "everything okay?",
        "you good?", "you good", "you alright?", "you alright", "you ok?",
        "you ok", "u good?", "u ok?", "u alright?",
        # bot-addressed
        "how are you document rag", "how's it going document rag", "how's it going bot",
        "how are you bot", "how are you assistant", "how's it going assistant",
        "document rag how are you", "bot how are you", "document rag how's it going",
        # mood / state
        "what's new", "what's new?", "whats new", "anything new",
        "what's happening", "what's going on", "whats going on",
        "what's the latest", "what's up with you", "how have you been today",
        # day-things variants
        "how is your day going so far", "how's the day treating you",
        "how is the day", "how is your week so far",
        "how is everything on your end", "how are things on your end",
        # non-English (~40)
        # Spanish
        "como estas", "como estas?", "cómo estás", "cómo estás?",
        "que tal", "qué tal", "qué tal?", "qué tal estás",
        "cómo te va", "cómo te va?", "cómo va todo", "cómo va todo?",
        # French
        "comment ça va", "comment ça va?", "ça va", "ça va?",
        "comment allez vous", "comment allez-vous", "comment vas-tu",
        "comment tu vas", "tu vas bien", "tu vas bien?", "ça roule",
        # German
        "wie geht's", "wie geht's?", "wie geht es dir", "wie geht es dir?",
        "wie geht es ihnen", "wie geht's dir", "alles gut", "alles gut?",
        "alles klar", "alles klar?",
        # Italian
        "come stai", "come stai?", "come va", "come va?", "tutto bene",
        "tutto bene?", "come state",
        # Portuguese
        "tudo bem", "tudo bem?", "como vai", "como vai?", "como está",
        "como está?", "como estás", "tudo certo", "tudo certo?",
        # Hindi
        "kaise ho", "kaise ho?", "kya haal hai", "kya haal hai?", "kaise hain",
        "kaise hain aap", "sab theek hai", "sab theek hai?",
        # Japanese
        "genki desu ka", "genki desu ka?", "ogenki desu ka", "o-genki desu ka",
        "choushi wa dou desu ka",
        # Mandarin
        "ni hao ma", "ni hao ma?", "ni zenme yang", "ni zenme yang?",
        # Korean
        "jal jinaeyo", "jal jinaesseoyo", "eotteokae jinaeyo",
        # Arabic
        "kayfa haluk", "kif halak", "kif halek", "shlonak",
        # extended pleasantries
        "hope everything's going well", "hope everything is going well",
        "hope your week is going well", "hope your week's going well",
        "hope you're having a productive day", "hope you are having a productive day",
        "hope you're staying well", "hope you are staying well",
        "hope you're doing alright", "hope you are doing alright",
        "hope you're doing okay", "hope you are doing okay",
        "hope all's well", "hope all is well with you",
        "hope all's well on your end", "hope all is well on your end",
        # day check-ins
        "how's your morning", "how is your morning",
        "how's your afternoon", "how is your afternoon",
        "how's your evening", "how is your evening",
        "how's your weekend going", "how is your weekend going",
        "how was your weekend", "how was your week",
        "how's the morning treating you", "how is the morning treating you",
        # status framings
        "all good on your end", "all good on your side",
        "everything good on your end", "everything ok on your end",
        "how's the day going", "how is the day going",
        "how's it been", "how's life treating you", "how is life treating you",
    ],
    # ────────────────────────────────────────────────────────────────────────────
    "identity": [
        # direct
        "who are you", "who are you?", "what are you", "what are you?",
        "what's your name", "what's your name?", "what is your name",
        "what is your name?", "tell me your name", "do you have a name",
        "what should i call you", "what do i call you", "what name do you go by",
        "may i know your name", "could you tell me your name",
        # capabilities
        "what can you do", "what can you do?", "what do you do", "what do you do?",
        "what are you able to do", "what are you capable of",
        "what are your capabilities", "what are your capabilities?",
        "what are you able to help with", "what can you help with",
        "what kinds of things can you do", "what sort of things can you do",
        "what types of things can you do", "list your capabilities",
        "describe your capabilities", "give me a list of your capabilities",
        "what features do you have", "what features do you offer",
        # intro
        "introduce yourself", "tell me about yourself", "tell me who you are",
        "tell me about you", "who exactly are you", "describe yourself",
        "give me an introduction", "give me an intro", "intro yourself",
        "introduce yourself please", "could you introduce yourself",
        "would you introduce yourself", "can you introduce yourself",
        # help framing
        "how can you help", "how can you help me", "how do you help",
        "how do you help users", "what kind of help can you provide",
        "what kind of help can you offer", "what type of help can you give",
        "what help can you provide", "what help can you offer",
        "what help do you provide", "what assistance can you provide",
        "what assistance do you offer", "in what ways can you help",
        # tasks
        "what tasks can you do", "what tasks can you perform",
        "what tasks can you help with", "what can you help me with",
        "what can you assist with", "what can you assist me with",
        "what topics can you cover", "what topics do you cover",
        "what subjects can you handle", "what subjects do you handle",
        "what domains do you cover", "what areas do you cover",
        # role / purpose
        "what's your role", "what is your role", "what's your purpose",
        "what is your purpose", "what's your function", "what is your function",
        "what is your job", "what's your job", "what do you do here",
        "why do you exist", "why are you here", "what are you for",
        "what's your goal", "what is your goal", "what's your objective",
        # about document rag
        "who is document rag", "what is document rag", "tell me about document rag",
        "are you document rag", "are you the document rag bot", "is document rag your name",
        "describe document rag", "what does document rag do", "what is document rag for",
        # powers / features / skills
        "what are your abilities", "list your abilities",
        "what are your skills", "list your skills", "what skills do you have",
        "what are your strengths", "what are you good at",
        "what are you best at", "what's your specialty", "what's your speciality",
        "what's your expertise", "what are you specialized in",
        "what are you trained on", "what data are you trained on",
        # limitations
        "what can't you do", "what can you not do", "what are your limits",
        "what are your limitations", "what are your boundaries",
        "what won't you do", "what will you not do", "what are you not good at",
        # type
        "are you a bot", "are you a bot?", "are you an assistant",
        "are you an assistant?", "are you ai", "are you an ai",
        "are you a chatbot", "are you a chat bot", "are you a virtual assistant",
        "are you a person", "are you human", "are you a human",
        "are you real", "are you a real person", "are you alive",
        "are you a robot", "are you a machine", "are you software",
        "are you a llm", "are you an llm", "are you a language model",
        "are you a large language model", "are you chatgpt",
        # punctuation + caps
        "WHO ARE YOU", "Who Are You?", "WHO ARE YOU?", "What Can You Do?",
        "WHAT CAN YOU DO", "what r u", "who r u", "what r u?", "who r u?",
        "Are you a bot?", "ARE YOU A BOT", "are u a bot",
        # bot-addressed
        "document rag who are you", "document rag what can you do", "bot who are you",
        "bot what can you do", "assistant who are you",
        "hi who are you", "hello who are you", "hey who are you",
        "hi what can you do", "hello what can you do", "hey what can you do",
        "document rag introduce yourself", "bot introduce yourself", "assistant introduce yourself",
        "document rag tell me about yourself", "bot tell me about yourself",
        "document rag what are you", "bot what are you", "assistant what are you",
        # what you do
        "what is your job here", "what is your job at document rag", "what do you specialize in",
        "what's your specialty", "what's your specialty?",
        "what kind of bot are you", "what kind of assistant are you",
        "what type of bot are you", "what type of assistant are you",
        "describe what you do", "describe what you can do",
        "describe what you're for", "describe what you are for",
        "what's your job description", "what is your job description",
        "what services do you provide", "what services do you offer",
        "what services can you provide", "list the services you provide",
        # what model / tech
        "what model are you", "what model are you based on",
        "what llm are you", "what llm are you based on",
        "what technology are you built on", "what tech are you built on",
        "what's under the hood", "what is under the hood",
        "what framework powers you", "what powers you",
        # purpose / scope
        "what's the point of you", "what is the point of you",
        "what problem do you solve", "what problems do you solve",
        "what use case do you serve", "what use cases do you serve",
        "what are you optimized for", "what are you optimised for",
        "what domain are you in", "what domain do you cover",
        "what's your scope", "what is your scope",
        "what's in scope for you", "what's out of scope for you",
        # capability question variants
        "how do you work", "how do you work?", "how does this work",
        "how does this assistant work", "how does this bot work",
        "what are you trained for", "what were you trained for",
        "what were you designed for", "what were you built for",
        "what were you created for", "why were you built",
        "why were you created", "why were you designed",
        # quick test phrases
        "describe yourself in one sentence", "introduce yourself in one sentence",
        "tldr who are you", "tldr what do you do",
        "in short who are you", "in short what do you do",
        # honor / address
        "are you mr document rag", "are you mrs document rag", "are you document rag the bot",
        "is document rag a bot", "is document rag an ai", "is document rag a chatbot",
        # help/support framing
        "what kind of questions can you answer", "what sort of questions can you answer",
        "what types of questions can you handle", "what questions can you handle",
        "what queries do you handle", "what queries can you answer",
        "can you answer technical questions", "can you answer product questions",
        "do you answer questions about the product", "do you handle product docs",
        "do you know about the product", "do you know about the documentation",
        # version / state
        "what version are you", "which version are you",
        "are you up to date", "are you the latest version",
        "when were you trained", "when were you last updated",
        # personality
        "what's your personality", "what is your personality",
        "do you have a personality", "do you have feelings",
        "do you have opinions", "what's your opinion",
        # politeness
        "may i ask who you are", "could you tell me who you are",
        "would you mind introducing yourself", "would you mind telling me about yourself",
        "if you don't mind who are you", "if i may ask who are you",
    ],
    # ────────────────────────────────────────────────────────────────────────────
    "meta_conversational": [
        # summarize
        "summarize our conversation", "summarize the conversation",
        "summarize this conversation", "summarize our chat", "summarize this chat",
        "summarize the chat", "summarize our discussion", "summarize this discussion",
        "summarize the discussion", "give me a summary", "give me a summary please",
        "summary please", "summary", "can you summarize", "can you summarize this",
        "can you summarize our conversation", "can you summarize our chat",
        "could you summarize", "could you summarize this", "would you summarize",
        "please summarize", "please summarize our conversation",
        "summarize what we've discussed", "summarize what we've talked about",
        "summarize what we covered", "summarize everything",
        "summarize everything we discussed", "summarize so far",
        "summarize the chat so far", "tldr", "tldr please", "tl;dr",
        "give me the tldr", "give me a tldr", "give me a recap",
        # what did we discuss
        "what did we discuss", "what did we discuss?", "what have we discussed",
        "what have we discussed?", "what did we talk about", "what did we talk about?",
        "what have we talked about", "what have we talked about?",
        "what were we discussing", "what were we talking about",
        "what's been discussed", "what's been talked about",
        "remind me what we discussed", "remind me what we talked about",
        # what did we cover
        "what did we cover", "what did we cover?", "what have we covered",
        "what have we covered?", "what topics did we cover",
        "what topics have we covered", "what subjects did we cover",
        "what subjects have we covered", "what subjects have we touched on",
        "what topics have we touched on", "which topics have we covered",
        "which subjects did we cover",
        # commands mentioned
        "what commands did we mention", "what commands have we mentioned",
        "what commands have we discussed", "what commands were mentioned",
        "which commands did we mention", "which commands have we discussed",
        "what commands came up", "what commands came up in our chat",
        "what cli commands did we discuss", "what cli commands were mentioned",
        # recap
        "recap", "recap please", "can you recap", "could you recap",
        "give me a recap", "give me the recap", "do a recap",
        "recap our conversation", "recap the conversation", "recap this conversation",
        "recap our chat", "recap our discussion", "recap so far",
        "recap what we discussed", "recap what we covered",
        # what did you say
        "what did you say", "what did you just say", "what was that",
        "what was that again", "what did you mean", "what did you mean by that",
        "can you repeat that", "could you repeat that", "would you repeat that",
        "please repeat that", "say that again", "say that again please",
        "could you say that again", "can you say that again",
        "what was your last response", "what was your previous response",
        "what was your previous answer", "what was your last answer",
        "what did you respond", "what did you answer",
        "repeat your last message", "repeat your last response",
        # going back to
        "going back to what we discussed", "going back to our earlier discussion",
        "going back to what we talked about", "going back to the earlier topic",
        "going back to the previous topic", "going back to what you said",
        "going back to your earlier point", "back to what we discussed",
        "back to what we were discussing", "back to our previous topic",
        "earlier you mentioned", "earlier you said", "earlier you talked about",
        "you mentioned earlier", "you said earlier", "you talked about earlier",
        "you brought up earlier",
        # history
        "what's our conversation history", "what is our conversation history",
        "show me our conversation history", "show me the history",
        "show me the chat history", "show me our chat history",
        "what's the history", "what is the history",
        "give me the conversation history", "give me the chat history",
        # last thing
        "what was the last thing", "what was the last thing you said",
        "what was the last thing we discussed", "what was the last thing we covered",
        "what was the last topic", "what was the last topic we discussed",
        "what was the previous topic", "what was the previous question",
        "what was the previous answer",
        # what all
        "what all have we discussed", "what all did we discuss",
        "what all have we covered", "what all did we cover",
        "what all did we talk about", "what all have we talked about",
        "what all topics did we cover", "what all topics have we covered",
        "what all subjects did we touch on", "what all has been discussed",
        # you mentioned X
        "you mentioned something earlier", "you said something about",
        "you mentioned a command", "you mentioned an option earlier",
        "you brought up something earlier", "you talked about something earlier",
        "you mentioned a setting", "you said something about that earlier",
        # refer back
        "refer back to our conversation", "refer back to our discussion",
        "refer back to what we discussed", "looking at our discussion",
        "looking back at our conversation", "looking back at our chat",
        "looking at the chat history", "based on our conversation",
        "based on what we discussed", "based on what we've covered",
        "based on the chat so far", "from our previous discussion",
        # bot-addressed
        "document rag summarize our conversation", "document rag what did we discuss",
        "document rag recap", "document rag what was the last thing you said",
        "bot summarize our conversation", "bot recap our chat",
        "assistant summarize the chat", "assistant what did we cover",
        # punctuation + caps
        "Summarize Our Conversation", "SUMMARIZE OUR CONVERSATION",
        "What did we discuss?", "WHAT DID WE DISCUSS",
        "Recap.", "RECAP", "Recap?", "Recap please.",
        "What was the last thing you said?", "What All Did We Cover?",
        # quick-form recall
        "remind me", "remind me please", "remind me what",
        "remind me again", "remind me of that", "remind me of the topic",
        "remind me what you said", "remind me what we discussed",
        "remind me what we covered", "remind me what we talked about",
        # again / repeat variants
        "say it again", "say it again please", "say all that again",
        "repeat please", "repeat that please", "repeat the last bit",
        "repeat the last part", "repeat the last response",
        "repeat what you said", "repeat what we said",
        "could you say it again", "would you say it again",
        "could you repeat it", "would you repeat it",
        # context lookups
        "what was the topic", "what was the topic again",
        "what was the question again", "what was my question",
        "what was my last question", "what was your last response",
        "what was your last reply", "what did you tell me",
        "what did you tell me earlier", "what did you tell me before",
        # bring back
        "bring back the last topic", "bring back the previous topic",
        "go back to the previous topic", "go back to what we discussed",
        "go back to that earlier topic", "back to that earlier topic",
        # show me what we did
        "show me what we discussed", "show me what we talked about",
        "show me the summary", "show me a summary",
        "show me the recap", "show me a recap",
        "show me what we covered", "show me the topics we covered",
        # list-form variants
        "list what we discussed", "list what we covered",
        "list the topics we covered", "list the topics discussed",
        "list the commands we mentioned", "list the commands discussed",
        # questions / queries we asked
        "what questions did i ask", "what questions have i asked",
        "what questions did we ask", "what queries did i make",
        "what queries did we make", "what queries have we made",
        # so far
        "so far what have we covered", "so far what have we discussed",
        "so far what have we talked about", "so far what did we discuss",
        "what's the gist so far", "what is the gist so far",
        "what's the gist of our chat", "what's the gist of our conversation",
        # main points
        "what were the main points", "what are the main points",
        "what were the key points", "what are the key points",
        "what were the highlights", "what are the highlights",
        "what were the takeaways", "what are the takeaways",
        "give me the main points", "give me the key takeaways",
        # everything we've done
        "everything we've discussed", "everything we have discussed",
        "everything we've covered", "everything we have covered",
        "everything we've talked about", "everything we have talked about",
    ],
}


# Hand-curated counter-examples for known misroute patterns.
# The classifier was learning `what does ... do?` from the identity training set
# (e.g. `what do you do?`, `what can you do?`) without enough technical counter-examples,
# so technical queries like `what does fenotify email enable do?` were leaking into identity.
# These entries are appended to the task corpus AFTER subsampling so they're always present.
TASK_PATTERNS = [
    # what does <CLI command> do?
    "what does analysis extract-artifact do?",
    "what does analysis extract-artifact do",
    "what does analysis duplicate malicious url timeout do?",
    "what does fenotify email enable do?",
    "what does fenotify email enable do",
    "what does fmps scan create do?",
    "what does aaa authentication attempts lockout do?",
    "what does the show interface command do?",
    "what does the show version command do?",
    "what does the config terminal command do?",
    "what does the upgrade command do?",
    "what does the backup command do?",
    "what does the restore command do?",
    "what does the snmp config command do?",
    "what does the ntp configure command do?",
    "what does the syslog server command do?",
    "what does this CLI command do?",
    "what does this command do?",
    "what does the previous command do?",
    "what does that command do?",
    # what does <feature> do?
    "what does artifact extraction do?",
    "what does FIPS compliance do?",
    "what does duplicate detection do?",
    "what does the fenotify feature do?",
    "what does the analysis feature do?",
    "what does the scan feature do?",
    "what does the lockout feature do?",
    "what does the rate-limit feature do?",
    "what does the authentication feature do?",
    "what does the trust manager do?",
    "what does the policy engine do?",
    "what does the alert pipeline do?",
    # what does <setting/option> do?
    "what does the timeout setting do?",
    "what does the threshold setting do?",
    "what does the verbosity setting do?",
    "what does the retention policy do?",
    "what does this option do?",
    "what does this parameter do?",
    "what does this flag do?",
    "what does this configuration option do?",
    "what does the --force flag do?",
    "what does the --dry-run flag do?",
    # what does X mean / return?
    "what does this error mean?",
    "what does this warning mean?",
    "what does this log entry mean?",
    "what does this status code mean?",
    "what does this exit code mean?",
    "what does this command return?",
    "what does this api return?",
    "what does the response contain?",
    "what does the output look like?",
    # how does X work?
    "how does the analysis pipeline work?",
    "how does the syslog integration work?",
    "how does duplicate detection work?",
    "how does authentication work in document rag?",
    "how does fenotify trigger emails?",
    "how does the rate limiter work?",
    "how does the upgrade process work?",
    "how does the backup process work?",
    # give me / show me / tell me <technical thing>
    # Counter-examples for casually-phrased task requests that were leaking into
    # meta_conversational (which monopolizes "give me <recap/summary/history>").
    "give me a few commands related to IPMI",
    "give me the commands for syslog setup",
    "give me the commands for IPMI",
    "give me the steps to configure NTP",
    "give me the command to enable FIPS",
    "give me the syntax for fenotify email enable",
    "give me the syntax for analysis extract-artifact",
    "give me the cli commands for backup",
    "give me the upgrade steps",
    "show me the commands for backup",
    "show me how to configure a syslog server",
    "show me the steps to upgrade the appliance",
    "show me the syntax for analysis extract-artifact",
    "show me how to enable artifact extraction",
    "show me the commands for snmp configuration",
    "tell me about the fenotify feature",
    "tell me how authentication works",
    "tell me what the rate limiter does",
    "tell me the steps to schedule automatic backups",
    "tell me about FIPS compliance on IVX",
    # list / which / what commands for X
    "list the commands for snmp configuration",
    "list the steps to enable artifact extraction",
    "list the available authentication options",
    "list the cli commands for fenotify",
    "list all the commands for backup",
    "which commands configure NTP",
    "which commands manage user accounts",
    "which commands are used for IPMI",
    "what commands are there for backup",
    "what are the commands for IPMI",
    "what are the cli commands for fenotify",
    "what are the steps to upgrade the appliance",
    # i need / i want / i'd like X (declarative requests)
    "i need the commands for syslog setup",
    "i need to know how to configure FIPS",
    "i need help with the upgrade process",
    "i want the syntax for show interface",
    "i want to enable artifact extraction",
    "i'd like the steps to upgrade the appliance",
    "i'd like to configure a syslog server",
    "i'd like the cli commands for IPMI",
]


GREETING_OPENERS = [
    "good morning,", "good afternoon,", "good evening,", "good day,",
    "hi,", "hello,", "hey,", "howdy,", "yo,", "sup,",
    "hiya,", "heya,", "morning!", "hey hey,", "hi hi,",
    "hi there,", "hello there,", "hey there,",
    "hello, good morning,", "hi, good morning!", "hi, good afternoon,",
    "hey, good evening,", "good morning, hi,", "hello! good morning!",
    "good morning! hope you're having a great day,",
    "hey, hope you're doing well,",
    "hi! hope this finds you well,",
    "hello! hope you're doing well,",
    "hey, hope you're having a good one,",
    "good morning! hope all is well,",
    "hi! quick one for you,", "hey! quick question,",
    "hello! just a quick one,", "good morning! just a quick question,",
    "hi! i had a question,", "hey! so i had a question,",
    "hello! i was wondering,", "hi! i wanted to ask,",
    "good morning! i need some help,", "hey! i need a hand,",
    "hi there! i was hoping you could help,",
    "hello there! i was hoping you could assist me,",
    "good morning! i was hoping you could help me out,",
    "hey, i was wondering if you could help me,",
    "hello, i have a question regarding",
    "good morning, i was hoping you could assist me with",
    "greetings! i need to know",
    "hello! i'd like some assistance with",
    "good afternoon, i'm looking for some help with",
    "good morning, i'd appreciate your help on",
    "hi team,", "hey all,", "hello everyone,",
    "hi folks,", "hey guys,",
    "hey hey! so,", "heyy,", "heyyy,",
    "omg hi,", "hii,", "hiiii,",
    "hi! btw,", "hey! anyway,", "hello! so anyway,",
    "hi assistant,", "hello bot,", "hey document rag,",
    "good morning document rag,", "hello there assistant,",
    "happy new year! quick question,",
    "merry christmas! just a quick one,",
    "happy holidays, i had a question,",
    "happy diwali! i needed some help,",
    "sorry to bother you,", "excuse me,", "pardon me,",
    "apologies for interrupting, but",
    "sorry for the trouble, i wanted to ask",
    "morning all,", "morning everyone,", "morning team,",
    "hey everyone,", "hello all,",
    "bonjour,", "hola,", "namaste,", "salut,", "ciao,",
]


PROBES = [
    # ── greeting ────────────────────────────────────────────────────────────
    ("hi",                                                          "greeting"),
    ("hello",                                                       "greeting"),
    ("hey",                                                         "greeting"),
    ("good morning",                                                "greeting"),
    ("good evening",                                                "greeting"),
    ("hey there",                                                   "greeting"),
    ("bonjour",                                                     "greeting"),
    ("hola",                                                        "greeting"),
    ("namaste",                                                     "greeting"),
    ("konnichiwa",                                                  "greeting"),
    ("guten morgen",                                                "greeting"),
    ("what's up",                                                   "greeting"),
    ("wassup",                                                      "greeting"),
    # ── thanks ──────────────────────────────────────────────────────────────
    ("thanks",                                                      "thanks"),
    ("thank you",                                                   "thanks"),
    ("ty",                                                          "thanks"),
    ("thanks a lot",                                                "thanks"),
    ("much appreciated",                                            "thanks"),
    ("appreciate it",                                               "thanks"),
    ("danke",                                                       "thanks"),
    ("gracias",                                                     "thanks"),
    ("merci",                                                       "thanks"),
    # ── farewell ────────────────────────────────────────────────────────────
    ("bye",                                                         "farewell"),
    ("goodbye",                                                     "farewell"),
    ("see you later",                                               "farewell"),
    ("take care",                                                   "farewell"),
    ("ciao",                                                        "farewell"),
    ("au revoir",                                                   "farewell"),
    ("ttyl",                                                        "farewell"),
    ("peace out",                                                   "farewell"),
    ("good night",                                                  "farewell"),
    # ── how_are_you ─────────────────────────────────────────────────────────
    ("how are you",                                                 "how_are_you"),
    ("how are you doing",                                           "how_are_you"),
    ("how's it going",                                              "how_are_you"),
    ("hope you're well",                                            "how_are_you"),
    ("what's good",                                                 "how_are_you"),
    ("como estas",                                                  "how_are_you"),
    ("comment ça va",                                               "how_are_you"),
    # ── identity ────────────────────────────────────────────────────────────
    ("who are you",                                                 "identity"),
    ("what can you do",                                             "identity"),
    ("introduce yourself",                                          "identity"),
    ("what's your name",                                            "identity"),
    ("are you a bot",                                               "identity"),
    ("tell me about yourself",                                      "identity"),
    ("what are your capabilities",                                  "identity"),
    # ── meta_conversational ─────────────────────────────────────────────────
    ("summarize our conversation",                                  "meta_conversational"),
    ("what did we discuss",                                         "meta_conversational"),
    ("what have we covered",                                        "meta_conversational"),
    ("recap",                                                       "meta_conversational"),
    ("what did you just say",                                       "meta_conversational"),
    ("what commands did we mention",                                "meta_conversational"),
    ("what all did we talk about",                                  "meta_conversational"),
    # ── task — greeting-prefixed technical questions must NOT misclassify ──
    ("hi, how do I configure duplicate malicious url timeout?",     "task"),
    ("hello, what does analysis extract-artifact do?",              "task"),
    ("hey, how do I set up syslog on my appliance?",                "task"),
    ("good morning, what command shows interface details?",         "task"),
    ("hi, I need to enable artifact extraction",                    "task"),
    ("what does analysis duplicate malicious url timeout do?",      "task"),
    ("show me the syntax for fenotify email enable",                "task"),
    ("what parameters does aaa authentication attempts lockout take?", "task"),
    ("what is the user role for fmps scan create?",                 "task"),
    ("how do I configure a syslog server using the CLI?",           "task"),
    ("how do I upgrade the appliance?",                             "task"),
    ("how do I schedule automatic backups?",                        "task"),
    ("how do I enable FIPS compliance on IVX?",                     "task"),
    ("what command configures NTP on the appliance?",               "task"),
    # ── "what does X do?" pattern — was previously misrouting to identity ───
    ("what does fenotify email enable do?",                         "task"),
    ("what does the show interface command do?",                    "task"),
    ("what does artifact extraction do?",                           "task"),
    ("how does duplicate detection work?",                          "task"),
    # ── "give me / show me / tell me / list / i need <technical>" pattern ──
    # Was previously misrouting to meta_conversational, which monopolizes
    # "give me <recap/summary/history>" framings.
    ("give me a few commands related to IPMI",                      "task"),
    ("give me the commands for syslog setup",                       "task"),
    ("give me the syntax for fenotify email enable",                "task"),
    ("show me the commands for backup",                             "task"),
    ("show me how to configure a syslog server",                    "task"),
    ("tell me about the fenotify feature",                          "task"),
    ("tell me how authentication works",                            "task"),
    ("list the commands for snmp configuration",                    "task"),
    ("which commands configure NTP",                                "task"),
    ("what are the commands for IPMI",                              "task"),
    ("i need the commands for syslog setup",                        "task"),
    ("i'd like the cli commands for IPMI",                          "task"),
]
