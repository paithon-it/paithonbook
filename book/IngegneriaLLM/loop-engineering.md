---
titolo_ricerca: "Loop engineering: il ciclo di verifica degli LLM"
descrizione: "Come progettare il ciclo in cui un LLM lavora: i componenti, il
  cancello di verifica e perché gli errori si moltiplicano a ogni passaggio."
---
# Loop engineering: progettare il ciclo

Nei primi anni dei grandi modelli linguistici, ogni gruppo che provava a
costruire qualcosa con un LLM si poneva sempre la stessa domanda: qual è il
prompt giusto? Si limava una frase, si aggiungeva un esempio, si spostava una
parola, come chi cerca la combinazione di una cassaforte. Poi, fra chi usa
questi strumenti per costruire sistemi in produzione, la domanda ha cominciato
a cambiare.

Nel giugno 2026 Addy Osmani ha attribuito a Boris Cherny una frase che
riassume questo cambiamento. In Anthropic Cherny è a capo di Claude Code, un
assistente di programmazione pensato per il terminale: gli si scrive una
richiesta, e il programma legge e modifica i file del progetto. Secondo Osmani,
Cherny non scrive quasi più prompt al modello, ma scrive **loop** (cicli), cioè
programmi che inviano quei prompt al posto suo {cite}`osmani2026loop`. La
frase non va presa come una provocazione: descrive uno spostamento del lavoro,
che passa dal singolo messaggio al sistema di controllo costruito attorno a
quel messaggio. È questo sistema a decidere quando il messaggio parte, con
quale contesto lo si accompagna, come si verifica il risultato e che cosa
succede dopo.

Con il loop si arriva al terzo dei tre cerchi, il più esterno, dopo il prompt
(il singolo messaggio) e il contesto (la finestra come sistema). Nel loop il
prompt e il contesto non sono più un testo che scrivi *tu, adesso*: diventano
un testo che un programma compone, invia al modello e rilancia a ogni
iterazione, magari mentre dormi. Peter Steinberger, in un post pubblicato in
quei giorni, dice quasi la stessa cosa: chi usa agenti che programmano non
scrive più prompt, ma progetta i cicli che li producono in automatico
{cite}`steinberger2026loops`. Osmani ne trae una conseguenza in parte tecnica e
in parte morale: a costruire il ciclo deve essere chi intende «restare
l'ingegnere», cioè continuare a capire l'esito e a risponderne, e non chi vuole
premere «vai» e andarsene.

Quasi tutto il vocabolario del loop engineering viene da chi costruisce questi
cicli, e non da gruppi di ricerca che li misurano. Inoltre è nato da pochi
mesi, e nessuno di questi nomi ha ancora avuto il tempo di affermarsi o di
cadere in disuso. Qui interessa ciò che quei nomi descrivono, cioè il
meccanismo, che con buona probabilità durerà più di loro; per questo gli
strumenti citati vanno letti come esempi di oggi, e non come parte della
materia.

## Il ciclo come unità di progetto

La parola «loop» ha due significati, e il secondo contiene il primo. Il primo
è il ciclo di un agente (osserva, ragiona, agisci), e il caso più comune è
quello che fai tu in una chat: chiedi, guardi la risposta, non sei convinto e
chiedi di nuovo, formulando meglio la richiesta. Questo ciclo lo fai girare tu,
a mano, e finisce quando chiudi la finestra. Il secondo significato è lo stesso
ciclo affidato a un programma, che lo avvia, lo ripete e ne conserva l'esito.
Cambia chi lo fa girare e chi decide quando è finito, e questo compito non
spetta più a una persona davanti a una tastiera.

[Nel loop engineering l'unità di lavoro è il ciclo, e non la singola
richiesta]{.pt-matita}: una sequenza di passi (*pianifica, esegui, verifica,
rifletti*) che, una volta conclusa, ricomincia e conserva ciò che ha imparato.
Ha la stessa forma del ciclo *osserva, ragiona, agisci* con cui lavora un
agente, ma si colloca un livello più in alto. Il loop engineering distingue
così due cicli, uguali nella forma e diversi nella funzione: il ciclo *interno*
dell'agente e il ciclo *esterno* che lo contiene.

`````{tab} Elementare

Un artigiano al banco lavora seguendo un ciclo breve: guarda il pezzo, decide
che cosa fare, lo fa e guarda di nuovo, e va avanti così finché l'oggetto è
finito. Questo è il ciclo *interno*: si svolge nella sua testa e nelle sue
mani, e dura quanto dura un lavoro.

Nella bottega del {doc}`capitolo sugli Agenti </Agenti/overview>` il lavoro era
diviso fra chi costruisce e chi collauda. Qui serve un terzo ruolo, che nessuno
dei due svolge: sopra l'artigiano c'è il **capobottega**. Il capobottega non
intaglia: decide *quando* si comincia (il lunedì mattina, oppure ogni notte
alle tre), tiene un registro del lavoro fatto, controlla il pezzo finito prima
di spedirlo e, se non va bene, lo rimanda indietro con un appunto. Il
capobottega è il ciclo *esterno*, ed è lui che il loop engineering progetta: la
cadenza, il registro, il controllo e la ripartenza, e non i singoli intagli.
Senza capobottega, anche un artigiano bravissimo lavora soltanto finché lo
guardi; con un buon capobottega lavora anche di notte, e ciò che consegna è già
stato controllato.

Finito un pezzo, l'artigiano se ne va, e la mattina dopo al banco siede un
altro artigiano, riposato e all'oscuro del lavoro del giorno prima. Tutto ciò
che deve sapere è scritto sul registro, e glielo mette davanti il capobottega:
la memoria della bottega sta nel registro, e non nella testa di chi intaglia.

In questa bottega l'artigiano e il capobottega sono entrambi dei programmi. Tu
sei il proprietario: non stai al banco e non fai i turni, ma decidi quanta
libertà lasciare al capobottega, e la bottega resta tua, insieme a tutto ciò
che ne esce.

`````

`````{tab} Superiore

Il **loop interno** è il ciclo dell'agente definito nell’{doc}`anatomia di un
agente </Agenti/overview>`, cioè *osserva → ragiona → agisci*. Il suo stato è
contenuto nella finestra di contesto ed è effimero: al termine della
conversazione va perduto.

Il **loop esterno** è l'oggetto che il loop engineering progetta, e possiede
proprietà che il loop interno non ha:

- è schedulato, cioè parte da solo, a una cadenza stabilita (un *cron*) o
  quando accade un certo evento (un *trigger*), e non soltanto quando una
  persona scrive una richiesta;
- ha uno stato persistente, conservato *fuori* dalla finestra, su disco o in
  un database, in modo che sopravviva alla singola invocazione (al contrario
  dello *scratchpad* degli agenti, che dura quanto la finestra);
- ha una verifica deterministica: un cancello che stabilisce se il ciclo è
  riuscito in base a un criterio esterno, e non all'autovalutazione del
  modello;
- spesso istanzia a ogni iterazione un agente nuovo, con un contesto pulito,
  che riprende lo stato dall'esterno invece di accumulare la cronologia
  all'infinito.

Descritto come un sistema di controllo, il loop interno è un controllore a
retroazione che opera all'interno di un singolo episodio; il loop esterno è il
supervisore che decide quanti episodi avviare, con quali condizioni iniziali e
con quale criterio giudicarne l'esito.

`````

Il ciclo esterno ha quattro stazioni, che la
{numref}`fig-loop-ciclo` mostra disposte in cerchio. La figura mette in
evidenza anche il dettaglio da cui dipende tutto il resto: alla stazione di
verifica c'è un **cancello**, cioè un controllo che decide se l'iterazione può
concludersi o deve essere rifatta, e questa decisione non spetta al modello.
Quando il lavoro tocca cose difficili da annullare (inviare una mail a un
cliente, cancellare dei dati, pubblicare qualcosa) si aggiunge un secondo
cancello, affidato a una persona. Per ora basta il primo.

```{figure} ../figures/loop-engineering-ciclo.svg
:name: fig-loop-ciclo
:alt: "Diagramma di un ciclo a quattro stazioni disposte in cerchio, percorse in senso orario: pianifica, esegui, verifica, rifletti, e da qui di nuovo a pianifica. La stazione di verifica è il cancello: da lì parte una freccia verso l'esterno, la consegna, che si imbocca solo se i test passano, e una freccia di ritorno verso la riflessione se invece falliscono."
:width: 90%

Il ciclo esterno del loop engineering: pianifica → esegui → verifica →
rifletti, chiuso ad anello. Alla verifica c'è il cancello: il lavoro che lo
supera esce e viene consegnato, quello che non lo supera torna indietro con il
motivo del rifiuto.
```

## I componenti di un loop

Il ciclo esterno si costruisce con strumenti concreti, e Cobus Greyling ne ha
raccolto un repertorio {cite}`greyling2026loop` in cui ogni voce risponde a un
problema pratico posto dal ciclo. Gli esempi vengono quasi tutti dalla
programmazione, che è il primo campo di applicazione di questi loop. Per ogni
voce diciamo prima a che cosa serve, che è la parte destinata a durare, e poi
come si chiama lo strumento che oggi la realizza.

- **La sveglia.** Il loop parte senza l'intervento di una persona, secondo una
  regola propria: ogni notte a un'ora stabilita, oppure ogni volta che accade
  un certo evento, ad esempio quando un programmatore aggiunge del codice al
  progetto. Nei sistemi che ospitano i programmi, l'orologio che avvia il loop
  a ore fisse si chiama *cron*; l'avviso che arriva quando accade l'evento si
  chiama *webhook*. Senza una sveglia non c'è un ciclo, ma soltanto un comando
  che qualcuno lancia a mano.
- **La copia di lavoro.** Ogni iterazione lavora su una copia separata dei file
  del progetto, e non sulla copia principale. In questo modo più iterazioni
  possono procedere insieme senza interferire, e le modifiche di ciascuna
  restano nella sua copia finché qualcuno non le accetta. Il programma che
  conserva il codice e la sua storia si chiama git, e in git ciascuna di queste
  copie separate prende il nome di *worktree*. Un worktree però non isola tutto:
  separa i file, ma non le risorse che i comandi lanciati al suo interno
  possono raggiungere (la rete, le credenziali, il resto del computer). Per
  proteggere queste risorse servono permessi minimi e un ambiente isolato.
- **Le istruzioni riusabili.** Le istruzioni non si riscrivono ogni volta: si
  raccolgono una volta sola in un pacchetto con un nome, che si conserva
  accanto al codice insieme alla storia delle sue modifiche. In questo modo una
  correzione fatta oggi vale per tutte le iterazioni successive (negli
  strumenti del 2026 questi pacchetti si chiamano *skill*). È l'idea, già
  incontrata nel {doc}`capitolo sugli Agenti </Agenti/overview>`, che un prompt
  vada trattato come il codice: archiviato, corretto in un unico punto e
  accompagnato dalla storia delle sue versioni.
- **Ruoli separati.** Il lavoro è diviso fra due agenti distinti, cioè fra due
  copie del modello, ciascuna con le sue istruzioni e la sua finestra
  di contesto: una produce il risultato, l'altra lo giudica.
- **Memoria esterna.** Ciò che il ciclo sa è scritto in file che il ciclo
  stesso legge e aggiorna a ogni iterazione, e non nella conversazione: ad
  esempio un file con il punto a cui si è arrivati e un altro con il piano e le
  decisioni prese. Questi file sono la memoria a lungo termine descritta nel
  {doc}`capitolo sugli Agenti </Agenti/overview>`, in una forma che può leggere
  anche una persona. Chi arriva la mattina dopo capisce così che cosa è
  successo durante la notte, senza dover rileggere una conversazione.
- **Le mani sul mondo.** Oltre a produrre testo, il loop agisce sul mondo:
  propone modifiche da sottoporre ad approvazione, risponde alle segnalazioni
  aperte (quelle che gli utenti scrivono quando qualcosa non funziona) e
  registra il suo lavoro nella storia del progetto. Può anche rivolgersi a
  programmi esterni, purché qualcuno gli abbia descritto quali operazioni sono
  disponibili e come si richiedono. Dal 2024 esiste per questo un protocollo
  aperto, adottato da più fornitori, che si chiama MCP (*Model Context
  Protocol*).

[A parte l'agente che giudica il lavoro dell'altro, nessuno di questi strumenti
usa il modello per decidere]{.pt-matita}: tutti fanno parte della struttura
costruita attorno al modello, detta in inglese *scaffolding*, che rende
ripetibile il suo lavoro. Il {doc}`capitolo sull'harness
engineering </Harness/overview>` la studia nel caso di lavori che durano ore.

### Due agenti, non uno: chi fa e chi controlla

Tra i componenti, la separazione fra chi fa e chi controlla merita un
chiarimento, perché a prima vista sembra uno spreco: il modello lavora due
volte invece di una, e il costo, in tempo e in denaro, raddoppia. La
separazione si giustifica quando il controllore sa o può fare qualcosa che chi
produce non fa: ha davanti dei criteri scritti, esegue i test, consulta la
documentazione. Se invece a rivedere un ragionamento è una seconda copia dello
stesso modello, con le stesse informazioni e senza alcun riscontro esterno, il
ragionamento non migliora, e a volte peggiora {cite}`huang2024selfcorrect`. In
inglese i due ruoli si chiamano *maker* (chi produce) e *checker* (chi
controlla).

`````{tab} Elementare

In una redazione lo scrittore prepara il pezzo, e il redattore lo legge, segna
che cosa non va e glielo rimanda. Potresti chiedere allo scrittore di
rileggersi da solo, ma sai bene come va a finire: l'autore è il peggior giudice
del suo testo, perché legge le frasi che *voleva* scrivere e non quelle che ha
scritto davvero. La separazione dei due ruoli serve a questo: il redattore non
ha visto la fatica di chi ha scritto, e giudica il risultato per quello che è.
Nel loop il *maker* scrive e il *checker* controlla, e sono due «persone»
diverse: due agenti separati, ciascuno con le sue istruzioni e il suo foglio
davanti.

Si può obiettare che le due «persone» sono copie dello stesso modello, e che
quindi ragionano allo stesso modo. Una parte della differenza, però, sta in ciò
che ciascuna ha davanti. Lo scrittore conosce il compito e tutta la strada che
ha percorso per svolgerlo, con le sue giustificazioni; il redattore vede
soltanto il risultato e i criteri con cui giudicarlo, e una strada che non ha
visto non lo può convincere.

La separazione non risolve tutto. Un modello chiamato a giudicare tende a
preferire il testo che ha scritto lui, e lo preferisce tanto più quanto meglio
lo riconosce come suo. Alcuni ricercatori lo hanno misurato usando un
controllore separato, a cui non si diceva quale testo fosse il suo: il
controllore riconosceva lo stesso il proprio stile. Restano poi i punti ciechi
che le due copie hanno in comune: ciò che il modello non sa vedere, non lo vede
nemmeno quando fa il controllore. Per questo [il controllore serve a migliorare
il lavoro, mentre il verdetto finale lo dà un cancello che non è un
modello]{.pt-matita}.

`````

`````{tab} Superiore

Lo schema prevede due sotto-agenti con contesti separati e prompt distinti. Il
*maker* riceve il compito e produce la modifica; il *checker* riceve soltanto
il risultato e i criteri, e restituisce un verdetto (passa / non passa)
accompagnato dalle motivazioni.

La separazione dei contesti raggiunge due scopi, ma non un terzo che le si
attribuisce facilmente. In primo luogo, il checker non vede la traiettoria del
maker: confronta il risultato con i criteri, senza conoscere le giustificazioni
con cui il maker ci è arrivato, e quindi non ne eredita le premesse sbagliate
(il *poisoning* della {doc}`sezione sul contesto <context-engineering>`). In
secondo luogo, la separazione attenua la correlazione dei fallimenti. Se lo
stesso agente, con lo stesso contesto, sbaglia nel produrre *e* nel giudicare,
i due errori sono fortemente correlati e il controllo è soltanto apparente.
Un checker con un contesto pulito, ed eventualmente con criteri più severi,
riduce questa correlazione, ma non la annulla.

Se maker e checker sono lo stesso modello, cambia il condizionamento ma non
cambiano i punti ciechi: un errore che nasce da una lacuna del modello viene
giudicato da entrambi allo stesso modo. Non sappiamo quanta correlazione resti:
non ci risulta una misura diretta fra due istanze dello stesso modello con
contesti separati.

Il terzo scopo, che la separazione non raggiunge, è eliminare la **preferenza
per sé** (*self-preference*). Un modello chiamato a giudicare preferisce i
testi che ha prodotto a testi equivalenti prodotti da altri, e lo fa tanto più
quanto meglio li riconosce come propri. Nell'esperimento di
Panickssery e colleghi il giudice è già una chiamata separata dello stesso
modello, a cui non si dice quale dei due testi sia il suo, e la preferenza si
manifesta lo stesso {cite}`panickssery2024selfpreference`. Il legame fra
preferenza e auto-riconoscimento è una correlazione lineare: i controlli degli
autori rendono plausibile che sia causale, ma non lo dimostrano.

Un giudice di un'altra famiglia di modelli non si riconosce nel testo, ma gli
stessi autori avvertono che un modello premia anche i testi che somigliano ai
propri: più che scomparire, il problema si sposta. È una delle ragioni per cui
[al di sopra del checker il cancello resta deterministico]{.pt-matita}. Degli
altri pregiudizi di un modello usato come giudice, cioè quelli legati alla
posizione e alla lunghezza, si occupa la {doc}`sezione su LLMOps
</MLOps/llmops>`. La separazione comporta infine un secondo passaggio di
inferenza (più token e più latenza), che va messo a bilancio come ogni altro
costo del loop.

`````

## Il cancello di verifica: verificare, non sperare

La stazione che dà senso a tutte le altre è la verifica: nel ciclo della
{numref}`fig-loop-ciclo` è il punto in cui si decide se l'iterazione è
riuscita. Qui la scelta di progetto è netta: [la verifica dev'essere
un cancello, e non una speranza]{.pt-matita}. Un cancello ha due soli stati,
aperto o chiuso, e non esiste uno stato intermedio, il «quasi passato». In
inglese questo controllo si chiama *validation gate*, cioè cancello di
convalida.

Nel caso del codice i controlli sono tre, tutti automatici. Il primo è che i
test passino: i test sono piccoli programmi scritti apposta per verificare che
il codice faccia ciò che promette. Il secondo è che il **linter** non segnali
problemi: il linter è un programma che rilegge il codice e ne individua le
trascuratezze, come un valore calcolato e poi mai usato, o una riga scritta in
un modo che confonde. Il terzo è che i **tipi** siano coerenti: ogni valore
deve essere del tipo che il codice si aspetta, un numero dove serve un numero e
un testo dove serve un testo. Questi controlli si eseguono *prima* di
considerare concluso il lavoro, e non dopo averlo già consegnato.

```{figure} ../figures/codex-2021.svg
:name: fig-codice-verificato
:alt: "Una descrizione in linguaggio naturale entra nel modello Codex, che genera del codice Python. Il codice non viene accettato così com'è: passa ai test unitari, e conta come corretto solo se li supera tutti. In basso a sinistra, la scheda del banco di prova HumanEval: 164 problemi, circa 7,7 test ciascuno."
:width: 96%

Il cancello, applicato al codice. Il modello propone; a decidere se la
proposta vale è l'esecuzione dei test, un giudizio che non dipende
dall'opinione di chi valuta, e che vale quanto i test.
```

La {numref}`fig-codice-verificato` mostra perché la programmazione è il campo
naturale di questi loop: per il codice esiste un **oracolo** (*oracle*)
automatico e gratuito. Qui «oracolo» non ha niente a che vedere con il futuro:
in informatica si chiama così un meccanismo capace di stabilire, senza margini
di discussione, se un risultato è giusto o sbagliato. Per il codice l'oracolo
sono i test, che si eseguono in un secondo e tutte le volte che si vuole. Si
tratta però di un oracolo parziale: quando un test fallisce il no è certo,
mentre il sì significa soltanto che i test scritti passano.

Fuori dal codice un oracolo di questo tipo non esiste: nessun programma sa dire
se una relazione è scritta bene o se un'interfaccia è comprensibile. In questi
casi il cancello va costruito a mano. Può essere una lista di controllo con
domande a cui si risponde sì o no («ci sono tutti i dati richiesti?», «le cifre
corrispondono a quelle del bilancio?»), oppure una persona che esamina il
lavoro prima della consegna. È qui che il loop engineering diventa difficile.

Il banco di prova della {numref}`fig-codice-verificato` è anche quello che ha
reso abituale questa forma di giudizio. Nel 2021, per valutare Codex (un
modello addestrato sul codice, antenato degli assistenti di programmazione di
oggi), OpenAI pubblicò **HumanEval**: 164 problemi scritti a mano, ciascuno con
una manciata di test, in cui una soluzione conta come corretta solo se li
supera tutti {cite}`chen2021evaluating`. È la forma pura del cancello, senza
giudizi e senza sfumature: il programma funziona o non funziona. HumanEval ne
mostra però anche il limite, che sta nel numero ridotto dei test. Liu e
colleghi hanno moltiplicato per ottanta i test di HumanEval, e su ventisei
modelli la quota di problemi risolti è diminuita, nei casi peggiori e in
termini relativi, del 19,3-28,9 per cento: la differenza era data da soluzioni
sbagliate che i test originali lasciavano passare {cite}`liu2023evalplus`.

Il ciclo che si svolge attorno al cancello (provare, essere respinti,
ripensarci, riprovare) ha invece dei precedenti in due lavori del 2022 e del
2023, descritti nel {doc}`capitolo sugli Agenti </Agenti/overview>` e riletti
qui dal punto di vista del loop. Il primo è ReAct {cite}`yao2023react`, che
mostra come intrecciare ragionamento e azione (pensare a parole *e* usare
strumenti) dia risultati migliori della sola azione. Poiché ogni passo del
ragionamento si appoggia a ciò che gli strumenti hanno restituito, ReAct
inventa meno fatti del ragionamento lasciato a sé stesso. Quest'ultimo è la
catena di pensiero della {doc}`sezione sul prompt <prompt-engineering>`
{cite}`wei2022chain`, che ragiona ad alta voce senza mai andare a controllare.

Questo non significa che ReAct sia sempre il metodo migliore, e sono gli
stessi autori a mostrarlo con le loro misure. Sulle domande che richiedono di
collegare più fatti la catena di pensiero resta di poco in vantaggio; sulle
affermazioni da verificare su una fonte passa in vantaggio ReAct; il
risultato migliore si ottiene usando i due metodi insieme, con la regola per
passare dall'uno all'altro descritta nella {doc}`sezione sul ciclo
dell'agente </Agenti/agenti-e-tool-use>`. Queste misure riguardano un modello
del 2022, ma resta vero che il metodo da cui conviene partire dipende dal
compito.

Il secondo lavoro è Reflexion {cite}`shinn2023reflexion`, che aggiunge
l'elemento mancante: dopo un fallimento l'agente riflette a parole sul proprio
errore, scrive questa riflessione in memoria e la ritrova davanti al tentativo
successivo. È la stazione «rifletti» del ciclo. Self-Refine fa la stessa cosa
all'interno di un solo tentativo e senza un segnale esterno: un unico modello
produce una risposta, la critica e la corregge, conservando nel prompt le
critiche precedenti {cite}`madaan2023selfrefine`.

Il limite di entrambi i metodi sta nell'origine del segnale. Senza un riscontro
esterno l'auto-correzione non migliora il ragionamento, e a volte lo peggiora;
i miglioramenti di Reflexion sul ragionamento dipendono da etichette che
dicono al modello se ha sbagliato {cite}`huang2024selfcorrect`. Per il codice,
nel lavoro originale di Reflexion è il modello stesso a scrivere i test, e su
uno dei due banchi di prova circa una su sei delle soluzioni che superano quei
test è sbagliata, come racconta la {doc}`sezione sul ciclo dell'agente
</Agenti/agenti-e-tool-use>`.

`````{tab} Elementare

Il cancello funziona come il tornello della metropolitana: se il biglietto è
valido passi, altrimenti resti fuori. Nessun tornello ti fa passare «a metà», e
non c'è modo di convincerlo: puoi essere sicurissimo del tuo biglietto, ma la
sbarra resta ferma lo stesso.

Se resti fuori, però, non è finita: leggi *perché* sei stato respinto
(biglietto scaduto, importo sbagliato), rimedi e riprovi. Un buon loop fa lo
stesso: prova, trova il cancello chiuso, legge il motivo del rifiuto (come uno
studente che rilegge le correzioni in rosso prima di riscrivere il tema) e
riprova tenendo conto di quel motivo. Ripete finché non passa, oppure finché
non ha esaurito i tentativi che gli hai concesso, e quel tetto è necessario:
altrimenti chi non riesce a passare resterebbe al tornello fino al mattino a
comprare biglietti nuovi, e i biglietti li paghi tu.

Il tornello, però, controlla soltanto ciò che sa leggere. Se
legge solo la data, un biglietto falso con la data giusta passa lo stesso; e se
il biglietto lo stampa chi deve entrare, il tornello non protegge più niente.
Per questo un cancello vale quanto le prove che esegue.

`````

`````{tab} Superiore

In pratica il ciclo ha la forma genera → verifica → raffina. La verifica è un
predicato deterministico ed esterno (la suite di test, il type-checker, il
linter) che restituisce un valore booleano, e non un giudizio del modello su sé
stesso. La riflessione alla maniera di Reflexion è invece *interna*: il modello
formula in linguaggio naturale una diagnosi dell'errore e la usa come contesto
per il tentativo successivo. L'affidabilità del ciclo dipende da questa
divisione dei ruoli: il modello propone, il cancello deterministico dispone. Al
giudizio del modello ci si affida per *migliorare* il lavoro, mai per
*dichiararlo concluso*: questo verdetto spetta a un criterio che il modello non
può compiacere.

Il predicato, però, è un oracolo incompleto. Con test deboli passano anche
correzioni sbagliate; e se a scrivere i test è il modello che viene giudicato,
o se il ciclo gli permette di modificarli, il cancello misura la coerenza del
modello con sé stesso, e non la correttezza del risultato.

Il loop termina alla prima verifica positiva oppure quando si esaurisce un
budget di $K$ tentativi. Il limite deve essere esplicito: senza di esso, un
ciclo che non converge continua a girare all'infinito consumando token. Se ogni
tentativo superasse il cancello con probabilità $h$, indipendentemente dagli
altri, la probabilità che il cancello resti chiuso dopo $K$ tentativi sarebbe
$(1-h)^K$. I tentativi dello stesso modello sono però correlati, perché un
errore già fatto tende a ripetersi, e la correlazione rende questa stima
ottimistica. In senso opposto agisce il feedback, che cresce a ogni tentativo
e, quando è utile, alza la probabilità di riuscita dei tentativi successivi.

`````

Lo scheletro del ciclo si scrive in poche righe di Python puro, che si possono
eseguire così come sono. Il generatore è un finto modello, poco più di una
caricatura: invece di ragionare, legge l'ultimo motivo di rifiuto e corregge
quell'errore. Fa però la cosa che conta, cioè lasciarsi guidare dal motivo del
rifiuto.

Il verificatore, invece, è reale: controlla che uno **slug** rispetti tre
regole. Lo slug è la parte di un indirizzo web che si ricava da un titolo: va
scritta tutta in minuscolo, con i trattini al posto degli spazi, e qui non può
superare i venti caratteri. Il ciclo continua finché il cancello non si apre, o
finché non finiscono i tentativi, e l'uscita del programma mostra il cancello
che respinge tre proposte e si apre alla quarta:

```python
# Un loop generate -> verify -> refine. Il generatore e' un finto LLM;
# il verificatore e' reale: e' il "cancello" (validation gate) del ciclo.

def verifica(slug):
    """Il gate: ritorna (ok, motivo). Nessun 'quasi': o passa o no."""
    if slug != slug.lower():
        return False, "deve essere tutto minuscolo"
    if " " in slug:
        return False, "niente spazi: usa il trattino"
    if len(slug) > 20:
        return False, f"troppo lungo ({len(slug)} > 20 caratteri)"
    return True, "ok"


# Finto LLM: legge l'ULTIMO motivo di rifiuto e corregge quello, come farebbe
# un modello a cui si passa il feedback. In un sistema vero qui c'e' il modello.
def genera(richiesta, feedback):
    if not feedback:                                  # primo tentativo, a freddo
        return "Guida Introduttiva a PyTorch"
    ultimo = feedback[-1]
    if "minuscolo" in ultimo:
        return "guida introduttiva a pytorch"
    if "spazi" in ultimo:
        return "guida-introduttiva-a-pytorch-per-tutti"
    if "lungo" in ultimo:
        return "guida-pytorch"
    return "guida-pytorch"


def loop(richiesta, max_tentativi=5):
    feedback = []  # la memoria del loop: cresce a ogni riflessione
    for i in range(1, max_tentativi + 1):
        candidata = genera(richiesta, feedback)      # execute
        ok, motivo = verifica(candidata)             # verify (il gate)
        print(f"tentativo {i}: {candidata!r} -> {motivo}")
        if ok:
            return candidata
        feedback.append(motivo)                      # reflect: annota l'errore
    raise RuntimeError(f"gate non superato in {max_tentativi} tentativi")


risultato = loop("crea uno slug per una guida a PyTorch")
print("accettato:", risultato)
```

```text
tentativo 1: 'Guida Introduttiva a PyTorch' -> deve essere tutto minuscolo
tentativo 2: 'guida introduttiva a pytorch' -> niente spazi: usa il trattino
tentativo 3: 'guida-introduttiva-a-pytorch-per-tutti' -> troppo lungo (38 > 20 caratteri)
tentativo 4: 'guida-pytorch' -> ok
accettato: guida-pytorch
```

```{figure} ../figures/cancello-che-respinge.svg
:name: fig-cancello-che-respinge
:alt: "Un'esecuzione del ciclo genera, verifica e raffina: la stringa candidata si riscrive a ogni tentativo, il cancello resta chiuso tre volte e si apre alla quarta, e ogni rifiuto lascia la sua riga nella colonna della memoria, che non ne perde nessuna."
:width: 100%

Lo stesso ciclo, ma in esecuzione. Il candidato riparte da capo a ogni
iterazione; i motivi del rifiuto no: si accumulano, e il generatore legge
l'ultimo. Alla quarta il cancello si apre, e le tre righe restano tutte lì.
```

Il programma non «capisce» nulla, eppure realizza le stazioni di verifica e di
riflessione del loop esterno, che la {numref}`fig-cancello-che-respinge` mostra
in funzione: un cancello che non fa eccezioni, una memoria dei fallimenti che
cresce e un tetto ai tentativi. Mancano la sveglia e lo stato su file, che in un
sistema reale fanno ripartire il ciclo la notte successiva; in quel sistema,
inoltre, il generatore è il modello e la `verifica` è la batteria di test del
progetto. La struttura del cancello, però, resta la stessa.

## Tenere il ciclo in mano: gli errori si moltiplicano

Un loop governato male serve soltanto a sbagliare più in fretta. Per capire se
un ciclo funziona si usano dei banchi di prova, che però hanno dei limiti.

```{figure} ../figures/swe-bench-agenti-programmano.svg
:name: fig-swe-bench
:alt: "Catena di valutazione: da una segnalazione di malfunzionamento vera, aperta su GitHub, e dal codice del progetto si parte; l'agente produce una modifica; la modifica viene applicata e sottoposta ai test che il progetto già aveva; e il verdetto è binario, il problema è risolto oppure no."
:width: 100%

Un banco di prova con un verdetto automatico. Il compito viene da una
segnalazione vera (una *issue*, nel gergo di chi programma), il giudizio dai
test che il progetto già aveva: né l'uno né gli altri li ha scritti chi
valuta.
```

Il banco di prova disegnato in {numref}`fig-swe-bench` è SWE-bench
{cite}`jimenez2024swebench`, già incontrato nel
{doc}`capitolo sugli Agenti </Agenti/overview>`. Il suo pregio, un verdetto
automatico affidato ai test, è anche il suo limite: un banco di questo tipo
misura soltanto ciò che i test sono in grado di rilevare, e i test non rilevano
tutto. Ad esempio, una modifica che supera i test ma lascia del codice più
difficile da leggere viene accettata comunque, e
nel punteggio non ne resta traccia. Il danno si manifesta più tardi, quando
qualcuno dovrà rimettere mano a quel codice, e per questo chi programma lo
chiama **debito tecnico** (*technical debt*).

Un riesame successivo del banco solleva due obiezioni più gravi. Esaminando a
mano le prove superate, Aleithan e colleghi trovano che in circa una su tre la
soluzione era già scritta nella segnalazione da risolvere: l'agente, cioè,
aveva la risposta sotto gli occhi insieme alla domanda (il riesame è riportato
per esteso nella {doc}`sezione sulla valutazione degli agenti
</Agenti/architetture-e-valutazione>`). Trovano inoltre che il 31% delle
correzioni accettate era sospetto, sbagliato o incompleto, e passava soltanto
perché i test erano troppo deboli per accorgersene. Esclusi i casi dubbi, il
tasso di successo dell'agente che misuravano scende dal 12,47% al 3,97%
{cite}`aleithan2024swebenchplus`.

Il 23 febbraio 2026 OpenAI ha smesso di pubblicare i punteggi ottenuti su
SWE-bench Verified, a causa di test difettosi e della contaminazione
{cite}`openai2026sweverified`. Un giudice automatico è uno strumento prezioso,
ma giudica soltanto ciò che qualcuno ha deciso di misurare, e per lo stesso
motivo un cancello vale quanto i suoi test.

Un loop ha tre limiti, e il primo è aritmetico: lungo il ciclo gli errori si
accumulano, come si è già visto per gli agenti. Chiamiamo $p$ la probabilità
che un singolo passo introduca un errore che nessuno intercetta
($p = 0{,}05$ vuol dire cinque volte su cento). La probabilità che quel passo
vada a buon fine è allora $1 - p$. Se ogni passo sbaglia indipendentemente
dagli altri, sempre con lo stesso rischio $p$, la probabilità che il loop
attraversi $n$ passi senza errori è

$$
P(\text{pulito}) = (1 - p)^n,
$$

dove $n$ è il numero di passi del ciclo. Moltiplicare fra loro venti fattori
appena inferiori a uno dà un risultato molto più basso di quanto sembri: con
$p = 0{,}05$ e $n = 20$ si ottiene $0{,}95^{20} \approx 0{,}36$. Su cento
iterazioni, trentasei arrivano in fondo pulite, cioè senza errori, e le
restanti sessantaquattro sbagliano in qualche punto. [Con un rischio del cinque
per cento a ogni passo, che a leggerlo sembra piccolo, la maggioranza delle
iterazioni contiene almeno un errore]{.pt-matita}.

Il calcolo vale però solo finché ogni passo sbaglia indipendentemente dagli
altri, e nei loop reali non è così: l'avvelenamento del contesto, visto con il
{doc}`context engineering <context-engineering>`, fa sì che un errore ne
provochi altri. Supponiamo allora che gli errori arrivino a grappoli, e che $p$
sia la frequenza media con cui i passi sbagliano. In questo caso la formula
$(1-p)^n$ è inesatta in un verso preciso: le iterazioni pulite sono *di più* di
quante ne preveda, e quelle sporche, cioè con almeno un errore, contengono più
errori. Il numero medio di errori resta lo stesso, ma si concentra in meno
iterazioni. Lo si verifica con un breve calcolo, usando il modello di contagio
più semplice: dopo un passo sbagliato, il passo successivo sbaglia una volta su
due.

```python
n, p = 20, 0.05   # venti passi, uno sbaglio ogni venti passi in media

# passi indipendenti: ognuno sbaglia con probabilita' p, qualunque cosa sia
# successa prima
pulito_indip = (1 - p) ** n

# errori a grappoli: dopo un passo sbagliato il successivo sbaglia con
# probabilita' r = 0,5; dopo un passo buono con una probabilita' q piu'
# bassa, scelta in modo che la frequenza media degli sbagli resti p
r = 0.5
q = p * (1 - r) / (1 - p)
pulito_grappoli = (1 - p) * (1 - q) ** (n - 1)

# gli sbagli attesi in un'iterazione sono n * p = 1 in tutti e due i casi:
# cambia solo come si distribuiscono fra le iterazioni
casi = (("indipendenti", pulito_indip), ("a grappoli", pulito_grappoli))
for nome, pulito in casi:
    print(f"{nome}: iterazioni pulite {pulito:.2f}, "
          f"sbagli per iterazione sporca {n * p / (1 - pulito):.1f}")
```

```text
indipendenti: iterazioni pulite 0.36, sbagli per iterazione sporca 1.6
a grappoli: iterazioni pulite 0.57, sbagli per iterazione sporca 2.3
```

A parità di frequenza media, cioè un errore ogni venti passi, le iterazioni
pulite salgono da 36 a 57 su cento, e ogni iterazione sporca contiene in media
2,3 errori invece di 1,6. Quando gli errori si provocano a vicenda, quindi, la
formula dei passi indipendenti è pessimistica sulla quota di iterazioni pulite,
e allo stesso tempo nasconde quanto siano gravi le iterazioni sporche.

Il motivo per cui il cancello di verifica è indispensabile sta nella
definizione di $p$, che non è la probabilità di sbagliare, ma la probabilità di
sbagliare senza che nessuno se ne accorga. Un cancello intercetta gli errori, e
quindi abbassa $p$; poiché la formula moltiplica fra loro venti fattori uguali
a $1 - p$, anche un piccolo miglioramento di $p$ pesa molto sull'intera
iterazione.

Ad esempio, supponiamo che il cancello intercetti tre errori su cinque, cioè
che porti gli errori che passano inosservati dal cinque al due per cento
($0{,}05 \cdot (1 - 0{,}6) = 0{,}02$). Su venti passi, le iterazioni pulite
salgono allora da trentasei a sessantasette su cento
($0{,}98^{20} \approx 0{,}67$). Se gli errori arrivano a grappoli, il cancello
ne elimina anche più dei tre su cinque che intercetta, perché fermando il primo
errore ferma anche quelli che questo avrebbe provocato.

Il cancello, però, lavora dentro il ciclo. Contro questa aritmetica esiste una
seconda difesa, che agisce invece dall'esterno: non concedere al loop tutta
l'autonomia fin dal primo giorno.

`````{tab} Elementare

Nessuno consegna le chiavi dell'azienda a un nuovo assunto il primo giorno.
Nella prima settimana scrive soltanto relazioni, che tu leggi: lui osserva e
riferisce, e a intervenire sei tu. In seguito può proporre delle correzioni,
che però passano dalle tue mani prima di essere applicate. Questo è il secondo
cancello, tenuto da una persona invece che da un programma.

Il livello successivo si conquista con i numeri: quante delle sue proposte
erano buone, e quante hai dovuto rifare. E di numeri ne servono molti: cento
proposte buone di fila non bastano per dire che sbaglia meno di una volta su
cento: ne servono circa trecento. Se in un certo numero di prove gli errori
sono stati zero, infatti, si può dire soltanto che il rischio è inferiore a tre
diviso quel numero: se fosse più alto, una serie così lunga senza errori
capiterebbe meno di una volta su venti.

Il confronto da fare è semplice: rileggere tutto ti richiede un'ora al giorno,
mentre ogni errore che la rilettura ferma ti avrebbe fatto perdere una giornata
intera, e ogni tanto ne capita uno. Quando l'ora di rilettura comincia a pesare
più degli errori che ti evita, il nuovo assunto può lavorare in autonomia,
anche di notte, ma entro un elenco scritto delle risorse che può toccare, e con
qualcuno che ogni tanto controlla come sta andando.

Per le cose che non si possono annullare (un pagamento già partito, un archivio
cancellato) viene comunque a chiedere il permesso, anche dopo dieci anni di
servizio. Con i loop succede lo stesso: l'autonomia si concede un gradino alla
volta.

`````

`````{tab} Superiore

L'autonomia si concede per livelli successivi, e il raggio d'azione si allarga
solo quando le metriche lo giustificano. La scala è quella del repertorio di
Greyling, che raccomanda di passare al livello superiore solo dopo che il
verificatore ha dato verdetti corretti per una settimana
{cite}`greyling2026loop`:

- **L1, solo report.** Il loop osserva e *propone*: apre una segnalazione o
  scrive una diagnosi, e una persona applica le modifiche. Il raggio d'azione
  sul sistema è nullo.
- **L2, correzioni assistite.** Il loop produce la modifica (una pull request,
  una patch) ma non la integra: al cancello c'è una persona, che la rivede e la
  fonde nel codice. Conviene restare a questo livello finché il costo di una
  revisione è minore del costo atteso di un errore integrato senza controllo,
  cioè finché $c_{\text{rev}} < p_{\text{err}}\, c_{\text{err}}$, dove
  $p_{\text{err}}$ è la frequenza degli errori che la revisione intercetta.
- **L3, non presidiato.** Il loop integra le modifiche senza revisione, ma
  entro i confini di una *allow-list*, cioè dell'elenco di ciò che gli è
  permesso toccare (quali file, quali comandi, quali repository), e sotto
  monitoraggio continuo.

La settimana è una regola pratica; il criterio che la rende misurabile è
statistico. Se in $m$ revisioni di L2 non si è trovato alcun errore, l'estremo
superiore dell'intervallo di confidenza unilaterale al 95% per il tasso
d'errore è $1 - 0{,}05^{1/m} \approx 3/m$ (la *regola del tre*). Ne segue che,
per poter dire che il loop sbaglia meno di una volta su cento, servono circa
trecento revisioni pulite, e che la stima di $p_{\text{err}}$ da usare nella
disuguaglianza di L2 è questo estremo, non lo zero osservato.

Ogni livello va accompagnato dalle difese che la {doc}`sezione sulla sicurezza
degli LLM </AIResponsabile/sicurezza-llm>` elenca, cioè i permessi
minimi necessari al compito (quali file, quali comandi, quali archivi) e la
conferma umana prima di ogni azione irreversibile. Il *worktree* separato di
ogni iterazione non rientra fra queste difese: impedisce che due iterazioni
parallele interferiscano, ma non limita ciò che i comandi possono raggiungere.

`````

Il secondo limite è più sottile, e nessun test lo risolve. Un loop produce
codice, modifiche e decisioni in quantità maggiore di quanto una persona
riesca a leggere, e il codice che nessuno ha letto resta un debito: un giorno
qualcuno dovrà capirlo, e lo capirà quando sarà necessario, cioè quando
qualcosa si sarà rotto. Addy Osmani chiama questo fenomeno **debito di
comprensione** (*comprehension debt*) {cite}`osmani2026comprehension`,
un'espressione che circolava già prima di lui.

I loop amplificano con la stessa efficienza il giudizio buono e quello
cattivo: una scelta iniziale azzeccata si estende in fretta a tutto il lavoro,
e una scelta sbagliata anche. Per questo la regola di Osmani, «restare
l'ingegnere», non è retorica: chi mantiene il sistema deve leggere ciò che il
loop consegna, e non limitarsi a guardare la spia verde dei test.

Il terzo limite è economico: a ogni iterazione il modello deve leggere del
testo, cioè dei token, e ogni chiamata al modello ha un prezzo; l'iterazione
occupa anche dei computer, che qualcuno prende in affitto. Un ciclo che parte
ogni notte ha dunque un costo ricorrente, e va messo a bilancio come qualsiasi
altra spesa. Poiché lavora quando nessuno lo guarda, va anche sorvegliato:
bisogna sapere quante volte è andato a buon fine, quanto è costata ogni
iterazione e quante volte è dovuta intervenire una persona, e serve un allarme
che scatti se qualcosa comincia a degenerare. Di come si mantengono in
funzione, giorno dopo giorno, i sistemi costruiti sui modelli si occupa il
{doc}`capitolo su MLOps </MLOps/overview>`.

`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Il terzo cerchio sposta l'attenzione dalla frase al processo: invece di
  cercare il messaggio perfetto, si progetta il ciclo che di messaggi ne
  produce tanti. Il ciclo che fai tu in una chat, chiedendo e chiedendo di
  nuovo, resta al suo interno, e sopra si aggiunge un capobottega che lo mette
  in moto, lo controlla e rimanda indietro il lavoro quando non va.
- Il ciclo del capobottega ha quattro stazioni (pianifica, esegui, verifica,
  rifletti), e alla verifica c'è un cancello. Come un tornello, il cancello ha
  soltanto due stati, aperto o chiuso: non esiste il «quasi passato».
- Il cancello non lo tiene il modello, ma un controllo automatico (per il
  codice, dei programmi di prova che vengono eseguiti da soli): il modello
  propone, il cancello dispone. Non basta chiedere al modello se ha finito,
  perché tende a rispondersi di sì, e preferisce il suo lavoro anche quando
  nessuno gli dice che è suo. Il cancello vale quanto le sue prove: se sono
  poche, o se le scrive chi viene controllato, lascia passare anche il lavoro
  sbagliato.
- Quando il cancello respinge il lavoro, ne serve il motivo, perché si riparte
  da lì e non da capo. Ai tentativi si mette sempre un tetto, altrimenti un
  ciclo che non converge continua a girare per sempre.
- Gli errori si moltiplicano: un ciclo lungo, con un rischio piccolo a ogni
  passo, finisce male più spesso di quanto suggerisca l'intuito. Con venti
  passi e un rischio del cinque per cento ciascuno, se i passi sbagliano
  indipendentemente l'uno dall'altro, si arriva in fondo puliti trentasei volte
  su cento, poco più di una volta su tre. Nei cicli reali un errore ne provoca
  altri: le iterazioni pulite sono allora parecchie di più, ma quelle sporche
  contengono più errori. In entrambi i casi il cancello è indispensabile.
- L'autonomia si concede un gradino alla volta, come a un nuovo assunto: prima
  soltanto relazioni da leggere, poi proposte da approvare, e solo alla fine, e
  soltanto entro confini scritti, il permesso di agire da solo. Ogni gradino si
  conquista con molti numeri, e non con una settimana fortunata. Per le cose
  che non si possono annullare si chiede sempre la conferma di una persona.
- Oltre agli errori, restano da tenere sotto controllo altri limiti: un ciclo
  produce più di quanto si riesca a leggere, e prima o poi il debito va saldato;
  amplifica il giudizio buono quanto quello cattivo; e ha un costo ricorrente,
  perché lavora anche quando non lo guardi.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Il loop engineering sposta il lavoro dal singolo prompt al sistema di
  controllo: invece di cercare la frase perfetta, si progetta il ciclo che di
  frasi ne produce tante. È il terzo cerchio, il più esterno, dopo il prompt e
  il contesto.
- I cicli sono due, annidati: il *loop interno* dell'agente (osserva →
  ragiona → agisci, già visto negli Agenti) e il *loop esterno* che il loop
  engineering progetta, schedulato, con uno stato persistente fuori dalla
  finestra e una verifica esterna.
- Il ciclo esterno ha quattro stazioni (pianifica → esegui → verifica →
  rifletti) e alla verifica un cancello deterministico; nei sistemi che
  compiono azioni irreversibili se ne aggiunge un secondo, umano. I suoi
  componenti sono lo scheduling, i worktree separati (che isolano i file, non i
  permessi), le skill riusabili, la separazione maker/checker, lo stato su file
  e l'integrazione con l'esterno (MCP/git/ticket).
- La separazione maker/checker elimina la contaminazione dovuta alla
  traiettoria del maker e attenua la correlazione degli errori, ma non elimina
  la preferenza per sé {cite}`panickssery2024selfpreference`. Una seconda copia
  dello stesso modello, senza un riscontro esterno, non migliora il
  ragionamento {cite}`huang2024selfcorrect`.
- La verifica è un cancello, e non una speranza: un predicato deterministico
  (test, lint, tipi) che il modello non può compiacere, e che vale quanto i
  test, perché con test deboli passano anche correzioni sbagliate
  {cite}`liu2023evalplus, aleithan2024swebenchplus`. Il modello *propone* (con
  la riflessione di Reflexion {cite}`shinn2023reflexion`, o intrecciando azione
  e ragionamento come ReAct {cite}`yao2023react`), il cancello *dispone*.
- Gli errori si moltiplicano lungo il ciclo: *se* i passi sono indipendenti,
  $(1-p)^n$ decade rapidamente; se l'avvelenamento del contesto li rende
  correlati, a parità di frequenza media $p$ la formula sottostima le
  iterazioni pulite e nasconde quanto sono gravi quelle sporche. L'autonomia
  si concede per livelli (Greyling): L1 solo report → L2 correzioni assistite
  con cancello umano, finché $c_{\text{rev}} < p_{\text{err}}\, c_{\text{err}}$
  → L3 non presidiato entro un'allow-list, con $p_{\text{err}}$ stimato per
  eccesso (regola del tre).
- I limiti: il debito di comprensione {cite}`osmani2026comprehension` (i loop
  amplificano il giudizio buono *e* quello cattivo, e chi mantiene il sistema
  deve leggere ciò che il loop consegna), la sicurezza (permessi minimi,
  cancelli umani nei punti irreversibili, come nel {doc}`capitolo sull’AI
  responsabile </AIResponsabile/overview>`) e il costo per iterazione, da
  mettere a bilancio e da monitorare come spiega la sezione su LLMOps. Quanto
  alle fonti, il vocabolario del loop engineering viene da chi costruisce
  questi sistemi, non da chi li misura: per questo si riporta il meccanismo,
  che dura, e non i nomi degli strumenti, che cambiano.
```

`````

I tre cerchi stanno uno dentro l'altro: la frase, il contesto che la circonda e
il ciclo che produce frasi a ripetizione. Il ciclo poggia su un'idea che vale
ben oltre i modelli linguistici: chi propone non può essere anche chi approva.
Finora, però, il ciclo è rimasto fuori dal modello, scritto da chi lo usa. Un
modello che ragiona ne porta una parte dentro la risposta: prova, rilegge,
scarta e riprova prima di rispondere, e la domanda su chi approva diventa una
domanda su chi controlla quei tentativi. È il tema dei {doc}`modelli che
ragionano </Ragionamento/overview>`.
