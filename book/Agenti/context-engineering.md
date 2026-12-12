---
titolo_ricerca: "Finestra di contesto e memoria di un agente"
descrizione: "Come si gestisce la finestra di un agente come un budget di token,
  che cosa tenere in memoria fuori dalla finestra e quanto costa ragionare."
---
# Il contesto è l'interfaccia: la finestra di un agente

Due squadre costruiscono un assistente che risponde ai clienti di un negozio.
Usano lo stesso modello, dello stesso fornitore, con le stesse impostazioni.
Eppure la prima ottiene risposte precise e nel tono giusto, mentre la seconda
riceve risposte vaghe, che descrivono politiche di rimborso mai esistite.
Nessuna delle due squadre ha addestrato il modello: la differenza sta tutta in
*che cosa* ciascuna scrive davanti al modello prima di premere invio, cioè in
quali istruzioni, quali esempi e quali documenti sceglie, e in quale ordine li
dispone.

Tutto ciò che sta «davanti al modello» si chiama *contesto*. Lo spazio che lo
contiene è la finestra di contesto, già incontrata nell’{doc}`anatomia di un
agente </Agenti/overview>`, e la sua ampiezza è il numero massimo di token che
il modello elabora in una volta, fissato da chi lo ha costruito (per esempio
128.000).

Per chi usa un modello già addestrato senza riaddestrarlo, l'unico modo di
guidarlo è il testo che gli si mette davanti. In altri termini, [il contesto è
l'interfaccia del modello, il punto da cui passa ogni istruzione]{.pt-matita}.
La capacità del modello di seguire ciò che trova nel contesto si chiama
*in-context learning*, cioè apprendimento dal contesto, ed è presentata nella
sezione {doc}`sui grandi modelli linguistici </Transformers/llm>`: si descrive
il compito nel contesto, se serve con due esempi, e il modello lo esegue senza
che i suoi pesi cambino. In questo modo si comanda un programma scrivendo in
italiano invece che in codice. Questo comando, come ogni altro, è potente e
fragile: basta una parola diversa perché la risposta cambi.

Il lavoro di preparare il contesto si chiama **context engineering**, o
ingegneria del contesto: è l'insieme delle strategie con cui si sceglie e si
mantiene, a ogni passo, il testo che entra nella finestra (istruzioni, esempi,
documenti recuperati, cronologia, risultati degli strumenti)
{cite}`anthropic2025context`. La trattazione completa sta nel
{doc}`capitolo su prompt, contesto e loop </IngegneriaLLM/overview>`. In
particolare, la {doc}`sezione sul context engineering
</IngegneriaLLM/context-engineering>` descrive come si progetta il contesto,
come lo si compone entro un budget, quali operazioni lo governano e in quanti
modi si degrada.

Per un agente la scelta è ancora più delicata, perché il ciclo osserva →
ragiona → agisci riempie il contesto da solo. Ogni pensiero, ogni chiamata a
uno strumento e ogni osservazione che ne ritorna è testo che si accumula nella
*cronologia*, cioè nell'elenco di tutto ciò che è stato detto e fatto fino a
quel momento. Se le osservazioni occupano migliaia di token, ad esempio,
bastano poche decine di passi per riempire buona parte della finestra. La
qualità delle risposte, inoltre, cala già prima del limite, perché la capacità
del modello di ritrovare un'informazione nel contesto diminuisce al crescere
dei token che il contesto contiene. Anthropic chiama questo fenomeno *context
rot*, il contesto che marcisce {cite}`anthropic2025context`. Decidere che cosa
tenere e che cosa togliere fa quindi parte del progetto dell'agente.

## La finestra come budget

La finestra di contesto si misura in token, non in parole né in pagine. Quanto
testo stia in un token dipende dalla lingua e dal tokenizzatore: in inglese un
token corrisponde grosso modo a una parola, mentre in italiano una parola ne
richiede spesso più di uno.

Riempire la finestra comporta tre costi, e il primo riguarda la memoria. Per
non ricalcolare a ogni passo ciò che ha già letto, il modello conserva le
chiavi e i valori dell'attenzione di tutto il contesto in una struttura detta
KV cache, il *taccuino* descritto nella {doc}`sezione sull'attenzione in pratica
</Transformers/attenzione-in-pratica>`. La KV cache cresce linearmente con il
numero di token. Prendiamo il modello da sette miliardi di parametri di quella
sezione, nella variante in cui ogni testa ha le proprie chiavi e i propri
valori (MHA): la sua KV cache occupa 512 KiB per token. Con 8.192 token arriva
già a 4 GiB, contro i 13 GiB dei pesi; con 128.000 token supera di diverse
volte lo spazio occupato dal modello stesso.

Il secondo costo è il tempo, perché il modello deve elaborare l'intero
contesto prima di produrre il primo token della risposta. Il terzo è il
denaro, perché i fornitori fanno pagare ogni token in ingresso e in uscita. Il
*costo per token* è una delle voci che LLMOps, la gestione operativa dei
modelli linguistici, tiene sotto controllo. Quando si usa la cache dei
prefissi, la parte del contesto che il modello ha già visto costa meno.

Un contesto più lungo del necessario comporta quindi una spesa più alta e una
risposta più lenta, e per questo [riempire la finestra fino al limite «per
sicurezza» è quasi sempre svantaggioso]{.pt-matita}.

La {numref}`fig-context-window` mostra come si riempie la finestra in una
sessione di lavoro; per leggerla occorre prima definire due delle sue voci. La
prima è il *system prompt*, cioè l'insieme delle istruzioni di fondo che il
programma antepone a ogni richiesta: sono uguali per tutte le richieste, e
l'utente non le vede né le scrive. La seconda sono le *definizioni tool*, cioè
il catalogo degli strumenti del {doc}`tool use </Agenti/agenti-e-tool-use>`,
con il nome, la descrizione e gli argomenti di ciascuno. Il modello legge il
catalogo come legge il resto del contesto, e quindi anche il catalogo consuma
token.

```{figure} ../figures/context-window.svg
:name: fig-context-window
:alt: "Una barra orizzontale rappresenta il budget di una finestra di contesto da centoventottomila token, ripartita in cinque segmenti, i primi quattro via via più larghi: il system prompt (circa seimila token), le descrizioni degli strumenti (diecimila), la cronologia della conversazione (trentacinquemila, e cresce a ogni turno), i documenti allegati (cinquantottomila) e, tratteggiato in coda, lo spazio che resta per la risposta: diciannovemila token. In fondo l'avvertenza che i valori sono indicativi."
:width: 92%

La finestra come budget da ripartire. Ogni segmento toglie spazio agli altri,
e l'ultimo (lo spazio per la risposta) è quello che si dimentica di contare
finché il modello non la tronca a metà.
```

La finestra va dunque trattata come un **budget**, cioè come una quantità
fissa da ripartire. I 128.000 token della figura (grosso modo un romanzo)
sembrano molti finché non li si divide fra cinque voci in competizione, perché
ogni token assegnato a una voce è tolto alle altre. Come ogni budget, anche
questo si può spendere male, ad esempio con una descrizione di strumento
troppo lunga, con una cronologia che nessuno accorcia o con dieci documenti
recuperati dove ne bastavano tre. Nessuna di queste scelte è un errore in sé,
ma insieme riducono lo spazio per la risposta, l'unica voce che nessuno pensa
a contare.

Anche quando lo spazio c'è, riempirlo può peggiorare la risposta, perché i
modelli usano meglio l'informazione che sta all’inizio e alla fine del
contesto e trascurano quella che sta nel mezzo. L'effetto si chiama *lost in
the middle* (perso nel mezzo), dal titolo dell'articolo in cui Nelson Liu e
colleghi lo hanno misurato {cite}`liu2024lost`. Per un agente la conseguenza è
diretta: i passi più vecchi della cronologia finiscono nel mezzo, fra le
istruzioni all'inizio del contesto e l'ultima osservazione alla fine. La
{doc}`sezione sul context engineering </IngegneriaLLM/context-engineering>`
descrive come l'effetto è stato misurato e come se ne tiene conto quando si
compone il contesto.

## La memoria: oltre la finestra

La finestra è la **memoria di lavoro** dell'agente: si consulta rapidamente,
ha uno spazio limitato e il suo contenuto si perde quando la conversazione
finisce. Un agente però deve ricordare anche ciò che va oltre il singolo
scambio: chi è l'utente, che cosa si è detto ieri, che cosa contengono mille
pagine di documentazione che non entrerebbero mai tutte insieme nella
finestra. Per questo serve una **memoria a lungo termine**, che sta
necessariamente *fuori* dal contesto.

`````{tab} Elementare

A mente tieni soltanto le poche cose che ti servono *ora*: le ritrovi subito,
ma lo spazio è poco e il ricordo svanisce. In un'agenda, invece, finisce tutto
quello che hai annotato nel tempo. Non la rileggi tutta ogni volta: quando ti
serve qualcosa, la apri alla pagina giusta.

Un agente si organizza allo stesso modo. Il suo tavolo di lavoro è la
finestra: per il breve termine ci tiene sopra un **foglio di brutta**, su cui
scrive i risultati intermedi, i conti lasciati a metà e gli appunti del
compito in corso. Per il lungo termine tiene fuori dalla finestra uno
**schedario**, e la sua abilità sta nell'estrarne solo la scheda che serve in
quel momento, invece di rovesciare tutto sul tavolo: non ci starebbe, e le
carte rimaste in mezzo al mucchio verrebbero trascurate.

Nello schedario finiscono tre tipi di materiale, che si recuperano in modi
diversi. I primi sono i **documenti**, che si vanno a cercare come abbiamo
visto parlando di RAG. Poi ci sono i **riassunti** di ciò che si è già detto:
quando una conversazione diventa troppo lunga, invece di tenerla tutta parola
per parola se ne conserva un sunto, che occupa una frazione dello spazio.
Infine ci sono i **fatti sull'utente**, cioè le poche informazioni che valgono
sempre (come si chiama, che lingua parla, che cosa ha già chiesto tre volte):
si tengono a parte e si rimettono davanti al modello quando servono.

Quando un lavoro è troppo grande per un tavolo solo, l'agente ne affida una
parte a un aiutante, che la svolge sul proprio tavolo e riporta soltanto il
risultato: sul tavolo dell'agente arriva una pagina, non tutte le carte che
sono servite a scriverla.

`````

`````{tab} Superiore

La memoria a breve termine è lo *scratchpad*, cioè uno spazio del contesto in
cui l'agente scrive i propri stati intermedi; la traccia ReAct del
{doc}`ciclo dell'agente </Agenti/agenti-e-tool-use>` ne è un esempio. La sua
durata coincide con quella della finestra. La memoria a lungo termine è invece
esterna e persistente, e la letteratura la organizza a livelli, sul modello
della memoria virtuale di un sistema operativo. In MemGPT
{cite}`packer2023memgpt` la finestra svolge il ruolo della memoria principale
e l'archivio esterno quello della secondaria, e il modello stesso decide che
cosa spostare fra le due.

Le forme ricorrenti della memoria esterna sono tre. La prima è il **database
vettoriale**: i ricordi (documenti, scambi passati) vengono codificati come
embedding e recuperati per similarità quando servono. È la RAG incontrata con
i Transformer, considerata però come un meccanismo di memoria e non soltanto
di recupero. La seconda è il **riassunto progressivo**: quando la cronologia
della conversazione si allunga, la si comprime in un sunto che ne conserva
l'essenziale con un numero di token molto minore, e si libera così spazio
nella finestra. La terza sono i **fatti strutturati** (preferenze, identità e
vincoli dell'utente), conservati a parte e reinseriti nel contesto quando sono
pertinenti.

Nelle pratiche descritte da Anthropic nel 2025 {cite}`anthropic2025context` le
stesse idee hanno nomi propri: la *compattazione*, che riassume la
conversazione e riparte con una finestra nuova; gli *appunti strutturati*,
conservati fuori dalla finestra; i *sotto-agenti*, ciascuno con una propria
finestra, che restituiscono all'agente principale soltanto un riassunto del
loro lavoro. Il problema difficile, però, sta a valle dell'archivio: è la
**politica di ammissione**, cioè il criterio che stabilisce quale parte di
tutto quel materiale debba occupare la finestra al passo corrente.

`````

[La memoria esterna non ha il limite della finestra, ma ogni voce che rientra
nel contesto ne consuma lo spazio]{.pt-matita}. La gestione della memoria pone
due problemi. Il primo riguarda la scrittura: che cosa conservare, come
aggiornare un fatto che cambia, quando dimenticare. Il secondo si ripresenta a
ogni passo, e consiste nel decidere quale parte del materiale debba occupare
la finestra *adesso*. Ogni riga dedicata al ricordo, infatti, sottrae spazio
al ragionamento.

## Pensare costa token: il ragionamento come context engineering

Anche far «ragionare ad alta voce» l'agente prima di agire è ingegneria del
contesto. Al modello si chiede di scrivere nel contesto i passaggi intermedi
prima della conclusione, cioè una catena di pensiero (*chain-of-thought*)
{cite}`wei2022chain`. Si spende così una parte del budget in token di
«pensiero» per ottenere risposte migliori. Il ragionamento, però, occupa
spazio nella finestra e allunga l'attesa, mentre il guadagno misurato si
concentra sui compiti matematici e simbolici {cite}`sprague2025cot`. Negli
altri compiti il vantaggio spesso non compensa il costo, e per questo il
ragionamento va riservato ai casi in cui serve.

Nei problemi che richiedono di pianificare, la stessa idea si può portare più
lontano. Invece di seguire un unico filo di ragionamento fino in fondo, si
aprono più strade, si valuta dove porta ciascuna e si torna indietro da quelle
che non promettono bene: è il **Tree of Thoughts** («albero di pensieri»)
{cite}`yao2023tree`. Il suo banco di prova più citato è il gioco del 24, in
cui quattro numeri vanno combinati con le quattro operazioni, usando ciascuno
una volta sola, per ottenere 24.

`````{tab} Elementare

Con 4, 9, 10 e 13 bisogna arrivare a 24. Chi procede a colpo d'occhio scrive
un'operazione dopo l'altra e spera di arrivarci; se al terzo passo i conti non
tornano, il tentativo è sprecato e si ricomincia da zero.

Chi procede con metodo, invece, fa un passo e si ferma a valutare. Prova
13 − 9 = 4 e scrive su un foglietto i numeri che gli restano: 4, 4 e 10. Prova
anche 10 − 4 = 6, e su un altro foglietto scrive 6, 9 e 13. Per ogni foglietto
si chiede se da lì si può arrivare a 24, e risponde «sicuro», «forse» o
«impossibile»: con 1, 1 e 2, ad esempio, non ci si arriva in nessun modo.
Scarta i foglietti impossibili, tiene i più promettenti e riparte da quelli,
un passo alla volta; se una strada si chiude, torna al foglietto precedente e
prova un'altra operazione. Da 4, 4 e 10 si arriva a (10 − 4) × 4 = 24: era la
strada giusta.

Ogni foglietto in più costa carta e tempo, quindi i due modi di procedere
vanno confrontati a parità di fatica. Sui giochi difficili un solo tentativo a
colpo d'occhio va a segno quattro volte su cento. Con cento tentativi, contando
il gioco come risolto se anche uno solo va a segno, si arriva a circa la metà
delle volte. Il metodo dei foglietti, che a ogni passo ne tiene i cinque
migliori e richiede una fatica paragonabile a quei cento tentativi, va a segno
tre volte su quattro.

`````

`````{tab} Superiore

Definiamo stato la sequenza $s = [x, z_1, \dots, z_i]$, formata dal problema
$x$ e dai pensieri $z_1, \dots, z_i$ prodotti fino a quel punto. Il metodo si
compone di quattro elementi {cite}`yao2023tree`. La *scomposizione* stabilisce
che cosa sia un pensiero: nel gioco del 24 è un'operazione con i numeri che
restano, e ogni soluzione ne richiede tre. Il *generatore* propone $k$ pensieri
successivi a partire da $s$, campionandoli in modo indipendente oppure, quando
lo spazio dei pensieri è ristretto, chiedendoli tutti insieme con un prompt di
proposta, in modo che non si ripetano. Il *valutatore*, che è lo stesso
modello, stima quanto sia promettente ciascuno stato; nel gioco del 24
campiona per ogni stato tre giudizi «sicuro / forse / impossibile». La
*ricerca* stabilisce quali stati espandere: in ampiezza (BFS), conservando a
ogni livello i $b$ stati migliori, oppure in profondità (DFS), potando lo
stato giudicato senza speranza e risalendo al padre. È ciò che una singola
catena di pensiero non consente: abbandonare uno stato poco promettente e
riprendere da uno precedente.

I risultati si riferiscono a GPT-4 (maggio 2023), su cento giochi difficili
tratti da una raccolta di 1.362. Una sola catena di pensiero ne risolve il 4%,
l'albero il 45% con $b = 1$ e il 74% con $b = 5$. Il confronto equo, però, va
fatto con un numero simile di token generati: per ogni gioco l'albero con
$b = 5$ ne produce circa 5.500 e cento catene circa 6.700 (stime
dell'articolo). A parità di token, quindi, l'albero va confrontato con cento
catene, contando il gioco come risolto se almeno una va a segno, il che
presuppone un oracolo capace di riconoscere il tentativo giusto. Le cento
catene arrivano così al 49%, contro il 74% dell'albero. Con $b = 1$ l'albero
(45%) resta poco sotto le cento catene, ma visita molti meno nodi. Rispetto
a una sola catena, l'albero costa molto di più in token, in tempo e in denaro.

`````

Il compromesso del context engineering è sempre lo stesso: la finestra è un
budget, e ogni elemento che vi entra (istruzioni, esempi, memoria recuperata,
il pensiero stesso del modello) [ha un costo, e va collocato dove rende di
più]{.pt-matita}. Era questo a distinguere le due squadre dell'inizio: che
cosa mettere davanti al modello, e in quale ordine.



`````{tab} Elementare

```{admonition} Da ricordare
:class: important
- Un modello già addestrato, se non lo riaddestri, non si programma scrivendo
  codice ma scrivendo il contesto: quello che gli metti davanti prima di fargli
  la domanda è l'unico comando che hai. Riempire bene quello spazio conta più
  di qualunque «frase magica».
- La finestra è piccola e costosa: ogni parola che ci metti occupa memoria,
  allunga l'attesa e si paga in denaro. Gli strumenti e la cronologia di un
  agente ne occupano una parte che cresce a ogni passo. Il modello usa bene
  l'inizio e la fine di ciò che legge e trascura il centro (in inglese si dice
  *lost in the middle* {cite}`liu2024lost`), ed è lì che finiscono i passi
  vecchi della cronologia.
- La memoria a breve termine è il foglio di brutta dentro la finestra, dove
  l'agente scrive i conti lasciati a metà. Quella a lungo termine è uno
  schedario esterno, da cui si estrae solo la scheda che serve in quel momento
  (i documenti recuperati, i riassunti di ciò che si è detto, i fatti
  sull'utente tenuti a parte); per i lavori grandi, poi, c'è un aiutante che
  riporta soltanto il risultato. Il problema difficile è decidere di volta in
  volta che cosa lasciare fuori dalla finestra, perché ogni riga spesa per
  ricordare è una riga in meno per ragionare.
- Anche pensare ha un costo. Far ragionare il modello a voce alta prima di
  rispondere {cite}`wei2022chain`, o fargli provare più strade e tornare
  indietro da quelle che non promettono bene (Tree of Thoughts
  {cite}`yao2023tree`), migliora la qualità delle risposte ma occupa spazio
  nella finestra. Per questo conviene usarli dove servono: il ragionamento
  scritto aiuta soprattutto nei conti e nella logica, l'albero nei problemi da
  pianificare, dove supera anche cento tentativi alla cieca.
```

`````

`````{tab} Superiore

```{admonition} Da ricordare
:class: important
- Per chi usa un LLM istruito senza riaddestrarlo, l'interfaccia è ciò che si
  mette nella finestra prima della richiesta. Il context engineering è
  l'insieme delle strategie con cui si scelgono e si mantengono a ogni passo i
  token del contesto {cite}`anthropic2025context`. In un agente la cronologia
  cresce a ogni passo, e la qualità cala al crescere dei token anche prima del
  limite (*context rot*).
- La finestra è finita e costosa. Ogni token pesa sulla cache delle chiavi e
  dei valori, sull'attesa del primo token e sul costo per token. La cache
  cresce linearmente con la lunghezza (512 KiB per token per un modello da
  sette miliardi a 16 bit con tutte le teste). Le definizioni degli strumenti
  e la cronologia occupano una parte della finestra che cresce a ogni passo.
  Si aggiunge l'effetto *lost in the middle* {cite}`liu2024lost`: i modelli
  usano bene l'inizio e la fine del contesto e male il centro, dove finiscono
  i passi più vecchi della traccia.
- La memoria a breve termine è lo *scratchpad* nella finestra; quella a lungo
  termine è una memoria esterna organizzata a livelli come la memoria virtuale
  (MemGPT {cite}`packer2023memgpt`), nelle forme del database vettoriale (il
  RAG), dei riassunti progressivi (la compattazione), dei fatti strutturati e
  dei sotto-agenti. Il problema difficile sta a valle, nella politica di
  ammissione: quale parte di quel materiale debba occupare la finestra al passo
  corrente.
- Anche il ragionamento è context engineering: la catena di pensiero
  (*chain-of-thought*) {cite}`wei2022chain` e la sua estensione ad albero, il
  Tree of Thoughts {cite}`yao2023tree`, migliorano la qualità delle risposte
  spendendo token di «pensiero». Il guadagno della catena si concentra su
  matematica e logica {cite}`sprague2025cot`; nel gioco del 24 l'albero con
  $b = 5$ risolve il 74% dei giochi, contro il 4% di una sola catena e il 49%
  di cento catene giudicate da un oracolo.
```

`````
